# D1 design: coordinates and the coordinate manager

What D1 builds: every dascore coordinate and the coordinate manager, in Rust, with dascore's API and behaviour at the pinned dev commit aa861252. The ground truth is `.scratch/dascore-aa861252/dascore/core/coords.py` (4,455 lines), `coordmanager.py` (1,664), `docs/notes/coordinates.qmd` (the contract), `coordinate_internals.qmd`, `identity.qmd`, and `tests/test_core/test_coord*.py` (about 10k lines of cases). Line numbers below are in those files.

## 0. What dascore has at aa861252

There are two coordinate classes. The old ones (`CoordRange`, `CoordArray`, `CoordMonotonicArray`, `CoordSegmented`, `CoordPartial`) were folded into `NumericCoord`. The kinds the brief names are forms of one `NumericCoord`:

| kind (brief) | dascore form | `evenly_sampled` | `step` |
|---|---|---|---|
| range, exact fractional step | one `Grid`, exact (`step_den > 0`), ticks are ns for time and the integers themselves | yes | whole-tick rounding of num/den |
| range, float | one `Grid`, float (`step_den == 0`), linspace arithmetic | yes | `step_num * stride` |
| array (unordered, or N-d) | one `Labels` window, direction 0 | no | None |
| monotonic array | one `Labels` window, direction ±1 | no | None |
| segmented runs | 2..n runs, each a `Grid` or `Labels`, chained in one direction | no | None |
| partial | one `Blank` (shape, optional start/stop, plus a stated step on the coord) | no | as stated |
| string and labels | `CoordString` (unicode array) | no | None |
| summary | `CoordSummary` (pydantic): envelope, exact grid terms, run records | — | grids only |

The public names dasrust must provide are `NumericCoord`, `CoordString`, `CoordSummary`, `concat_coords`, `get_coord`, `CoordManager` and `get_coord_manager`, as `docs/mvp_api.md` lists them.

## 1. Rust type model (`dasrust-core`)

### 1.1 Values

```rust
enum DType {
    Int { bits: u8, signed: bool },
    Float { bits: u8 },            // 32 | 64
    DateTime { unit: TimeUnit, mult: u32 },
    TimeDelta { unit: TimeUnit, mult: u32 },
    Str { chars: usize },          // numpy '<U{n}', UCS4
    Bool,
    Opaque { descr: String },      // complex, float16, longdouble, object, bytes, records
}
```

- **Order.** Byte order is recorded per stored array (`Store.big_endian`), not per `DType`. `np.result_type` canonicalizes the coordinate dtype to native, while a store's id hashes the array as given (`'>f8'` included); see 4.1.
- **Ticks.** `DType::tick_scale()` follows `_tick_scale` (2191): 1 for ints, ns per unit for time, None for `Y`, `M` and generic.
- **Scalars.** `enum Num { I(i64), U(u64), F64(f64), F32(f32), PyInt(i128), PyFloat(f64), Time { ticks: i64, unit, kind: M|m } }`. The numpy kind and NEP 50 strength travel with every scalar: numpy scalars are strong, Python int and float weak. Float grid labels, `step` types and scalar hashes all depend on it. Move this in from the earlier engine's `chunk.rs::Num` and `plan.rs`, reorganized.
- **Exact helpers** (`values/exact.rs`): i128 floor division and divmod (Python semantics), gcd, round half to even, `simplest_between` (2181), `limit_denominator`, and float `as_integer_ratio` and `nmant` per width.
- **Nulls.** NaT is `i64::MIN`. NaN is any float NaN; its bytes are kept, since ids hash them.

### 1.2 Runs

```rust
enum Run { Exact(ExactGrid), Float(FloatGrid), Labels(Window), Blank(Blank) }

struct ExactGrid { origin: i128, num: i128, den: i128, phase: i128, count: i64 }
// label k = origin + floor((phase + k*num) / den); normalized as Grid.__post_init__:
// (whole, phase) = divmod(phase, den); g = gcd(num, den, phase); divide all three by g.

struct FloatGrid { origin: Num, step: Num, count: i64, window: Option<Parent> }
struct Parent { count: i64, k0: i64, stride: i64 }   // Grid.parent_count/k0/stride
// labels reproduce Grid.labels operation for operation: num==1 or time/object kind →
// start + i*step in numpy promotion; else linspace: last=(start+step*n)-step,
// wide=result_type(start,last,0.0), delta, spacing, where(i==n-1, last, i*spacing+start).astype(dtype)

struct Window { store: Arc<Store>, count: i64, offset: i64, stride: i64 }  // stride may be < 0
struct Store { id: OnceLock<Id>, dtype: DType, big_endian: bool, shape: Vec<usize>, bytes: Buffer }
// Buffer = Arc<dyn AsRef<[u8]> + Send + Sync>: owned bytes, or a held read-only numpy array (§5)
struct Blank { shape: Vec<usize>, start: Option<Num>, stop: Option<Num> }
```

- **Exact grid methods** (from `Grid`): `labels(idx, dtype)` splits num as `whole, part = divmod(num, den)` so only `count*den` must fit int64 (`Grid.labels`). Then `ticks_as(dtype)`: a coarser time unit floors from ns (`_ticks_as`). Also `sliced(first, stride, count)` (`Grid.sliced`), `index_of(ticks, forward)` (`Grid.index_of`, exact), `step(dtype)` (`round(num/den)` ticks, `timedelta64[ns]` for time even when the labels are coarser), `step_exact` (`Fraction(num, den*1e9)` for time), `canonical`, `resized`, and `check(dtype)` (`_check_grid`: `count*den < 2^63`, end ticks inside the dtype).
- **Float grid methods.** `sliced` keeps the parent window unless `Grid._float_arithmetic_exact` allows a flat grid. Time and object origins take the plain `origin + first*step` path. `resized` drops the window (`Grid.resized`).
- **Stores** are copied once on the way in, as `_store` copies, and are immutable. The id is `hash_array(array as given)`, computed on first use. Object arrays get a random uuid id, as dascore does. A `Window` is checked against its store (`_check_window`).
- **Native width.** A store's typed view reads its bytes in place at the dtype's own width: float32 stays float32 and narrow ints stay narrow, with no widened copy beside the bytes; a big-endian store is read with a byte swap. Bounds and searches read these views directly.
- **Fusing** (`_fuse_runs`). Two exact grids fuse when `run.ideal_origin == prev.ideal_origin + prev.count*num/den`. Two float grids fuse when their steps are equal and `prev.origin + prev.count*step == run.origin` in numpy arithmetic, or when their parent windows continue. Two windows fuse when they share a store and stride and the offsets continue. Empty runs drop when there are several; a blank must be alone.

### 1.3 Coordinates

```rust
struct NumericCoord {
    runs: SmallVec<[Run; 1]>, dtype: DType, units: Option<UnitStr>, shape: Vec<usize>,
    stated_step: Option<Num>,          // blank only; otherwise derived
    cache: OnceLock<…>,                // offsets, bounds, direction, labels (native width), data_id, min, max
}
struct StringCoord { values: Arc<Store /* U */>, shape: Vec<usize>, cache: OnceLock<…> }
enum Coord { Numeric(NumericCoord), Str(StringCoord) }
struct CoordSummary { dtype, min, max, step, units, dims, len, data_id,
                      step_numerator, step_denominator, origin_offset, run_count, runs: Option<Vec<RunRecord>> }
```

Construction validates as `NumericCoord._validate_runs`:

- runs must be non-empty;
- empty runs drop, and a blank must be the only run;
- runs fuse, and unread stores drop;
- dtype: stated, else `result_type` of the stores, else the blank's time ends, else float64; grids alone must state it;
- exact grids are checked against the dtype;
- shape: one window gives its windowed store shape (N-d allowed); otherwise the sum of counts, and N-d with several runs is refused;
- `step` is the grid's step for one grid, the stated step for a blank, and None otherwise.

Everything is immutable and `Send + Sync`. Caches are `OnceLock`s in the core value, behind its `Arc`. The labels are filled there once, at the dtype's native width, and every Python wrapper over the same `Arc` exports that one buffer (§5).

**The GIL.** Arguments are converted before a coordinate's engine call, and no coordinate or manager call calls back into Python. Any kernel linear in samples (inference, hashing, label fills, label comparisons behind `==`, `isin` and `intersect1d`, unordered min and max) runs detached from the GIL above a size threshold, applied in the one `engine()` wrapper of `dasrust-py`. Kernels that run in parallel use the engine's one pool (lazy-and-readers.md §4.1).

### 1.4 Families: what each must preserve

| family | dtype kept | NaN/NaT | reversed | empty (len 0) | len 1 |
|---|---|---|---|---|---|
| int8..int64, uint* | yes. Exact grids keep `np.asarray(anchor + tick).dtype` (NEP 50, so int32 stays int32) | n/a | descending exact grid, negative num; uint spacings signed via int64 (`_diffs`) | blank `(0,)` with the array's dtype | one label in a window; with `step=`, a one-sample grid |
| float64, float32 | yes. Float grids carry origin and step kinds | labels may hold NaN: unordered, so no grid; `_bounds` uses nanmin/nanmax | descending float grid | as ints | as ints |
| datetime64, timedelta64 [ns] | exact ns grids | NaT labels are unordered; all-null arrays become a blank of that dtype (4341) | yes | as ints | as ints |
| datetime64, timedelta64 coarser | ranges take the float-grid path with time arithmetic. Inferred labels can be an exact ns grid floored into the unit (`_fractional_grid`). Summaries of such grids state no step (3535). | as ns | yes | as ints | as ints |
| str, bytes, object-of-str | `CoordString`: bytes decode UTF-8, object becomes U (`_coerce_text_array`) | — | lexicographic flags | `U{itemsize}` | sorted=True, reverse_sorted=False |
| bool, complex, float16, longdouble, object | stored labels only | — | — | — | — |

The last row is the Opaque family: a store with shape and id only. See decisions for whether to go further.

### 1.5 Units

- **Into Rust.** Only the canonical unit string comes in, as `dascore.units.get_quantity_str(units)` returns it, which is also what the id hashes. pint stays in Python.
- **Out of Rust.** `coord.units` returns `dascore.units.get_quantity(unit_str)`, which dascore caches.
- **Time.** A time-like dtype forces units to `s` (`_check_time_units`, 503).
- **Conversion factors** come from Python, applied the way dascore applies them, so the floats match. Rust returns a conversion plan; the Python edge calls `dascore.units.convert_units` on each item; Rust rebuilds the runs (`_converted_run`, 3409). The plan per run:
  - blank: ends;
  - window: its labels array, giving a new store;
  - grid: first label, `step*0` as the anchor, and step, with step = `convert(step) − convert(anchor)` (affine units cancel);
  - an exact grid with `den != 1` is refused.
- **Bounds with units** (`select`, `get_sample_count`, pad lengths) are converted at the edge into the coordinate's units. A `percent` bound becomes `Bound::Percent(f)`: Rust resolves it to `f/100 * coord_range(extend=False)` and forces relative.

## 2. Operations (dascore semantics)

Each row gives the semantics to reproduce. The exact wording of errors is in section 4.

### 2.1 `get_coord` (4042): dispatch order

1. `segments=` goes to `concat_coords(*segments, units)`. A stated step contradicting a segment's step raises.
2. `runs=` (+ `sources`, `dtype`, `step`) builds a `NumericCoord` (sources are trusted by id). A blank stating start, stop and step for a range of its own length is that range (4245).
3. `data` and `values` together raise. `min` and `max` alias `start` and `stop`.
4. No data, with `shape`: a 1-D nonzero shape with ≥2 of start, stop, step is a range. Anything else is a blank. A failed float range is a blank too, but a failed exact range raises.
5. No data and no shape: start, stop and step are all required, and give a range.
6. `data` given:
   - a Quantity splits into magnitude and units (an explicit `units` wins);
   - an int is a blank of that length;
   - a coordinate is returned as is (a dascore one is converted to dasrust);
   - tz-aware pandas becomes UTC;
   - non-ndarrays get `atleast_1d`; a 0-d ndarray stays 0-d (a scalar coordinate) unless `snap=False`, which makes it one label;
   - text makes a `CoordString`, refusing units and step;
   - size 0 is a blank;
   - size 1 is one stored label, or a one-sample grid if a step is stated;
   - a stated `step` goes to the declared-step path (2.1c);
   - `snap=True` goes to the released path (2.1d);
   - 1-D strictly monotonic data without nulls goes to inference (2.1b);
   - all-null unordered data is a blank of that dtype (f/m/M kinds);
   - anything else is stored labels.

**2.1a Range resolution** (`_range_run`, 2141):
- `_exact_dtype` (1647) picks exact ticks for ns time or int anchors with int (or Fraction) steps. A Fraction or `(num, den)` step on anything else raises. An int span the count does not divide falls back to floats.
- `_exact_run` (2033) resolves the grid in this order: Fraction step (×1e9 for time), explicit `step_numerator/denominator/origin_offset`, scalar tick step, span/count.
  - It refuses `den < 1`, `0 < |num| < den` and a phase outside `[0, den)`.
  - Count from span is `max(1, ceil(round(float(Fraction(span*den − phase, num)), 1)))`, with a sign check.
  - A start missing beside a given stop is `divmod(stop*den − count*num, den)`.
- `_float_run` (2090):
  - shape completion: the stated length wins when one of start, stop, step was missing;
  - ints with a near-integer step become an int step;
  - the stop snaps to `start + step*ceil(round((stop−start)/step, 1))`;
  - length is `round(span/step)`, or 1 if start == stop;
  - sign check; the dtype is `asarray(start + step).dtype`.

**2.1b Inference** (`_labels_to_runs`, 3699): kinds other than `iufmM` are stored.
1. `_fractional_grid` (2205): in the labels' own tick unit, the simplest fraction step ≥100 ticks whose floors hold every label, at most 256 tightening passes. It must also pass `_grid_holds`.
2. Otherwise try candidate steps `[diff0]`, plus `(last−first)/(n−1)` for floats, through `_range_run(start=v0, step, shape)`. The first grid holding every label bit-exactly wins.
3. Otherwise the last candidate wins if it holds floats within twice the float allowance (`_restated`, 3727). The allowance is `_float_allowance` (1560): `max(1e-6·|step|, 4·spacing(max|v|))` in the stored float dtype, where float64 values exactly representable in float32 count as float32.
4. Otherwise the labels are stored.

**2.1c Declared step** (`_exact_coord` with a step, 4444, then `_step_runs`, 3739):
- `_declared_step` (1502) accepts only whole Fractions (seconds for time) and refuses zero or non-finite steps. It also needs 1-D strictly monotonic values.
- The step is signed by direction.
- `_on_grid` (1536) gives each spacing's whole-step count, or None if any spacing is under one step or off by ≥½ step. None, or ints on a non-integer step, means stored labels.
- The labels split where counts ≠ 1. Past `max_index_runs` splits, the result is stored, with a warning (`_too_many_segments`, 2330).
- Each block is `_range_run(block[0], step)` and must pass `_restated`, else the whole array is stored.

**2.1d `snap=True`** (the released snap):
- `_maybe_get_start_stop_step` (4193): monotonic; unique diffs uniform, or `np.allclose(diffs, median, rtol=1e-3)`. The step is `sorted_diffs[n//2]`; the max is `min + (n−1)·step` for ints and time, else the last label.
- A `_fractional_grid` wins, without the holds check.
- Else range, `change_length(n)`. Uniform keeps it; otherwise `_released_or_exact` (4364) decides between the snapped grid, the exact grid, the spread snap and the stored labels, by shift ≥ ½ step.

### 2.2 Indexing (`__getitem__`, 2744)

| input | result |
|---|---|
| blank | the same shape with a full step-1 slice is `self`; anything else is `Blank(new shape)`, which drops start and stop |
| int, 1-D | bounds check (`IndexError`), then the label as a numpy scalar of the dtype |
| slice, 1-D | `...` endpoints become None; an empty range becomes `get_coord(data=empty, units)` (a blank that keeps units); else `_window_runs` |
| int or bool-mask array, 1-D (`_take`, 2780) | strictly monotonic positions one stride apart are a slice. A reorder or repeat, unordered labels, or a single stored run gives `get_coord(data=values, snap=False)`. Otherwise one segment per stretch per run, or past `max_index_runs` one stored run with a warning. |
| anything else (N-d, tuples) | numpy indexing of `values` (at the edge). A 0-d result is the scalar. A grid source re-infers; otherwise `snap=False`. |

`_window_runs` (2830):
- it finds the runs it reaches by bisection over the offsets, then takes each run's span with `_run_span` (3574);
- a run taken whole is kept as is;
- a grid is sliced;
- a window is re-windowed, then `_promoted` (2168): any 2+ labels with one unique nonzero diff that a grid holds exactly become that grid, so two labels always do;
- a negative stride reverses the run order.

`index(indexer, axis)` (2857, 1159): a slice with no axis is `self[slice]`; otherwise a tuple indexer, and a 0-d result is one label.

### 2.3 Selection

| method | semantics |
|---|---|
| `select(args, relative, samples)` (2863) | **Blank** (unless `samples=True` without `relative`): any value bound or array raises; open bounds return `(self, slice(None))`. **Array**: with `samples`, ints only (`isin(arange, a)` mask); a bool array is used as is; values give `isin(values, onto_grid(a))` as a bool indexer. **`samples`**: `_validate_sample_values`, then `_to_slice` (an int i is `i:i+1`, -1 is `-1:`). **Unordered**: `_select_by_mask` (`>=` and `<=`, returning int positions, or `self` if all match, or `empty()` if none). Otherwise: `_get_slice_tuple` (absolute reversed bounds swap; crossed relative bounds give `empty()`). A grid takes `_get_index` both ends (forward = sorted for the start, = reverse_sorted for the stop), swaps for descending, and returns `slice(start or None, stop+1)`. Several runs use `_run_window` (each run answers from its edges, and boundary runs trim themselves). One window uses `_window` (searchsorted left and right, negated for descending). A degenerate slice gives `(empty(), slice(0, 0))`. Returns `(self[out], out)`. |
| bounds (`_get_compatible_value`, 1063) | A Quantity converts at the edge, and percent forces relative. None, NaN, NaT and `...` (non-array) mean open. Relative: time values become timedelta; `sign ≥ 0` gives `min + v`, else `max + v`. Then `get_compatible_values`: datetime dtype applies `to_datetime64`, timedelta applies `to_timedelta64` (at the edge; numbers are seconds). |
| `_get_index(v, forward)` (2969) | 0-d unwraps. Stored labels use `_searched_index`. A float grid uses `_get_float_index(onto_grid(v))`. A zero step has its own rule. An exact grid uses `index_of(_bound_ticks(v))`, where float bounds ceil or floor toward the inside, coarse time rounds to the unit edge, and values clip to int64. A non-finite float maps to len or -1. Out-of-range gives None (forward < 0, or backward ≥ len). |
| `_get_float_index` (3047) | With a parent window: `_range_searchsorted` (binary search over evaluated labels, `utils/indexing.py`). Else `round((v−start)/step, 10)`, then ceil or floor, then `_include_reached` (step one sample toward the bound if that label reaches it). |
| `onto_grid` (`_onto_grid`, 1571) | Float grids only, float values only: a value within `2·_float_allowance(ends, step, dtype)` of a grid label becomes that label. The scalar fast path for simple float64 grids gives the same answer. |
| `order(array, relative, samples)` (632) | Blank: value queries raise. Samples: ints only; positions outside `[-n, n)` raise `CoordError` (`_refuse_order_missing`). Values: `onto_grid`, values missing from the coord raise, then searchsorted with duplicates expanded (left and right), negated for descending. Unordered goes through numpy `argsort` at the edge. Returns `(self[inds], _maybe_array_to_slice(inds, n))`. |
| tolerance and snapping | `select` has no tolerance parameter. The only slack is `onto_grid` and the float-index rounding above. `get_discontinuities` takes a `GapTolerance` (2.5). |

### 2.4 Changing a coordinate

| method | semantics |
|---|---|
| `BaseCoord.update(**kw)` | A blank goes to `new`. Otherwise it compares each kwarg with `model_dump()` via `all_close`, and drops the "unchanged" ones (a step within `np.isclose` is ignored). `dtype` is ignored. Others go to `update_limits`. `values=` gives `get_coord(data=values, units=new or own)`. `units=` then converts (it does not set). |
| `NumericCoord.new(**kw)` | Data or values give `get_coord(data, units=kw.units or own, step=kw.step)`. `segments=` gives `get_coord(segments, units)`. An equal dtype drops. Empty kwargs return self; units alone go to `set_units`. A blank rebuilds from shape, dtype, start, stop and step. Stored labels give `get_coord(data=values, units, **kw)`. A grid: start = label 0, stop = label n, step = own, plus the shape unless stop or step is given. An exact grid without `step=` goes through `_grid_coord(terms)` so a fractional step survives. |
| `NumericCoord.update_limits(min, max, step)` | Blank: `new(step)`. One grid (`NumericCoord._range_limits`): all three raise `ValueError`; min+max give exact span/len as `Grid(min, num, den, n)` if ≥1 tick, else a float range; step re-resolves from label 0 with the shape kept; min and max shift (`_shifted`). Otherwise: several runs with both min and max raise `ParameterError`; more than one parameter raises `ValueError`; a step on several runs raises `ParameterError`; a step on labels is `snap().update_limits(step)`; min or max shift. |
| `NumericCoord._shifted(delta)` | Windows get `values + delta`, a new store. Exact grids move the origin by `to_tick(delta)` (a non-integer refuses). Float grids rebuild from label 0 + delta with `step(dtype)`, dropping the parent window. The dtype is kept for exact grids, else `asarray(min + delta).dtype`. |
| `NumericCoord.change_length(n)` | Blank: 1-D only, `Blank((n,), start)` (the stop drops). Not a grid: `NotImplementedError` naming the class. Grid: validate n, same n returns self, else `resized`. |
| `BaseCoord.set_units(u)` | `units_match` returns self; else rebuild with the new units. Strings refuse real units. |
| `BaseCoord.convert_units(u)`, `NumericCoord._convert_units` | Matching units return self; time returns self; no units set them; otherwise each run converts in its own form (1.5). |
| `BaseCoord.simplify_units()` | `get_factor_and_unit(simplify=True)` at the edge, then `convert_units`. |
| `NumericCoord.snap(step, max_shift, warn)` | A blank, or one grid with no step, returns self. `NumericCoord._spread`: a single label gets step 1 in the coord's units (1 s for time); time uses `round(ns/(n−1))` ns, with months and years through days; otherwise `(max−min)/(n−1)`, which makes ints float. `assert step > 0` (constant labels hit an `AssertionError`). Reversed for descending, then `change_length(n)`. `NumericCoord._on_step`: positions are `rint((v−v0)/step)`; two labels on one position raise; then `get_coord(data=v0+pos·step, step=step)`. `max_shift` raises past its value; `warn` warns (`UserWarning`) past 1 step. |
| `NumericCoord.sort(reverse)` | A blank returns `(self, slice(None))`. Monotonic: same direction returns `(self, slice(None))`, else `(self[::-1], slice(None, None, -1))`. Unordered: numpy `argsort` at the edge (unstable, so ties depend on numpy; see oddities), reversed if asked, then `get_coord(data=values[argsort])`. |
| `BaseCoord.align_to(other)` | Equal coords give `(self, other, slice(None), slice(None))`. N-d raises. A blank on either side gets only a length check. Two exact grids with equal steps whose ideal origins differ by a whole number of steps share one lattice: their intersection and both indexers are computed arithmetically from the grid terms, as slices, with dascore's equality and ordering and no labels built. Otherwise `intersect1d` of values, then each `order`s it. |
| `BaseCoord.reduce_coord(dim_reduce)` | `empty`: length 1 returns self, else `Blank((1,), dtype, units)`. `squeeze`: None. A name or callable is applied to `values` at the edge (`_AGG_FUNCS`, `_reduce_time_like`), then `update(values=atleast_1d(r))`. Anything else raises `ParameterError`. |
| `BaseCoord.empty(axes)` | Zeros the shape and returns `get_coord(data=np.empty(shape, dtype))`, a blank with no units. |

### 2.5 Questions a coordinate answers

| method | semantics |
|---|---|
| `_get_slice_tuple(sel, relative)` (1104) | `sanitize_range_param` (tuple, list or slice; a slice step raises; length 2), then compatible values, then absolute swap. Private in dascore. |
| `get_sample_count(v, samples, enforce_lt_coord)` (1227) | 1-D and evenly sampled, else `CoordError`. `samples` needs an int (`ParameterError`). Else `compat(v, relative=True) − min`, then `_samples_in` (exact grid: `Fraction(ticks)/|num/den|`; else `/|step|`). Floats snap to the nearest whole when within `10·|spacing(min)/step|`. Then ceil; `enforce` raises past the length. |
| `get_next_index(v, samples, allow_out_of_bounds, relative)` (1299) | Needs sorted (`CoordError`). Samples wrap negatives unless OOB is allowed. Values go through compat and `onto_grid`. Out of bounds raises `ValueError` unless allowed; when allowed, samples are returned raw and stepped coords use `_out_of_bounds_indices`. Then clamp, then the forward index. A sized input gives an array, else a numpy int. |
| `coord_range(extend)` (936, 3163) | `extend` on an uneven coord raises. An exact grid gives `|label(n) − label(0)|` in ticks (timedelta ns for time). Otherwise `max − min (+|step|)`. |
| `min()`, `max()` | Grid ends, or nanmin/nanmax of windows (`_bounds`), as numpy scalars of the dtype. A blank gives start or stop as stated, else `_get_nullish` (Python `nan`, or NaT of the dtype). |
| `sorted`, `reverse_sorted`, `evenly_sampled`, `degenerate`, `step_exact`, `runs_count`, `segments` | `_direction` (2676): runs must each go one way and every seam must continue it; a single label is ascending. `evenly_sampled` is one grid. `degenerate` is a 0-d or empty shape. `step_exact` is exact grids, or whole ints and timedelta steps. |
| `==` (2392) | Grids are compared by their end labels first. Then the dumped fields, with windows spelled as labels, through `values_equal` (`np.isclose`, rtol 1e-5, atol 1e-8, with nulls at the same positions). Failing that, for 1-D non-blank coords, the labels are compared again with `runs` and `step` ignored, in 2^18-sample chunks. Equal labels make equal coords however they are split. |
| `approx_equal(other)` (1378) | Identity; shape; blanks by `==`; identical all-grid runs; else `all_close(values)` (where nulls match anything). |
| `get_discontinuities(kind, tolerance)` (971, 3447) | `kind` must be `all` or `gaps` (`ParameterError`). The tolerance resolves as `GapTolerance` (number = absolute excess; timedelta and Quantity convert at the edge). Rows: one run of labels reports every spacing ≠ the signed median magnitude; several runs report each boundary with the previous run's step (a grid step, the last spacing of labels, or None). A pandas frame is built at the edge with dascore's construction (`index`, `before`, `after`, `delta`, `excess`), and `gaps` filters by `is_gap`, which Rust implements, including the timedelta slack (`utils/gaps.py:237`). |

### 2.6 `concat_coords(*coords, units)` (3586)

1. Mappings become coords; non-coords and non-numeric coords raise. Degenerate inputs are skipped; none left raises. `units` sets, not converts.
2. `_check_concat`: 1-D and monotonic; one dtype kind; ns not mixed with other time units; equal units.
3. The direction comes from the first multi-sample input, else the given order. Stores are unioned (an id held by two unlike arrays raises).
4. All inputs' segments are sorted by `min()` (reversed for descending). `_check_chain` checks the direction and strict non-overlap.
5. One `NumericCoord` of all runs, which fuses.

### 2.7 Identity: `data_id`, byte for byte

`data_id = H("coord", payload, encoded=True)`. That is the 32-hex BLAKE2b-128 of the ASCII text of `json.dumps([1, "coord", payload], sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)`.

| coordinate | payload |
|---|---|
| NumericCoord | `["dascore.core.coords.NumericCoord", unit_str, [shape…], str(np.dtype(dtype)), [run_id, …]]`, plus `["step", hash_scalar(step, "step")]` appended for a blank with a step |
| CoordString | `["dascore.core.coords.CoordString", null, ["array", hash_array(values)]]` |

| run | `run_id` |
|---|---|
| exact grid | `["grid", origin, num, den, phase, count]` (ints, after normalization; origin may pass int64) |
| float grid | `["float", hash_scalar(origin, "start"), hash_scalar(step, "step"), count]`, plus `parent_count, k0, stride` with a parent window |
| window | `["labels", store_id, count, offset, stride]`, the whole store's id plus the window |
| blank | `["blank", hs(start, "start"), hs(stop, "stop")]`, where `hs` of None is `["none", null]` |

- **The class strings are dascore's.** dasrust hashes `dascore.core.coords.NumericCoord` and `…CoordString`, not its own class names, so ids match.
- **`hash_scalar(v, name)`** (797) is `["scalar", hash_array(np.asarray([conform(v)]))]`. `conform` casts to the coord dtype (a step of a time coord casts to `m8` of the same unit) and keeps the cast only if it round-trips equal, else keeps the value. NaN never conforms. A Python int goes to int64, or uint64 past int64.
- **`hash_array(a)`** (`utils/array.py:1420`) is BLAKE2b-128 over:
  - an 8-byte little-endian length;
  - the ASCII header `json.dumps([a.dtype.str, list(a.shape)])` with default separators, so `'["<f8", [3]]'`;
  - the C-order bytes, if any.
- **Store ids** hash the array as given: its byte order, its U width.
- **Cached.** `data_id` is cached. `_identity()` returns `("coord", data_id)`, which dascore's id encoder uses whenever a coordinate is an operation parameter.
- **Move in** `idhash.rs` from the earlier engine (the JSON writer, `h`, `hash_scalar`) into `values/ids/`.

### 2.8 Summaries

- **`to_summary(dims)`** (1184, 3528): min, max, `step` only if evenly sampled, dtype, units, dims, `len` (`shape[0]`, or 1 for 0-d) and data_id. Also `run_count`; `runs` (`RunRecord(count, min, max, step)` per run) when `1 < n ≤ max_index_runs`; and for an exact grid with tick scale 1, `step_numerator`, `step_denominator` and `origin_offset = phase`. An exact grid on coarse time states `step = None`.
- **The `CoordSummary` constructor** (260):
  - the dtype comes from `min`'s Python type when unset (`str(np.dtype(type(min)))`);
  - min, max and step cast with `ensure_consistent_dtype`: time to ns, ints to int, floats to float, NaN kept;
  - runs are conformed;
  - attribute input derives the dtype after validation.
- **`to_coord`**: only range-like summaries convert. With exact terms (`len` required): `_grid_coord(terms, start = min if num ≥ 0 else max, shape=(len,))`, where a coarse time unit splits the offset into whole ns. Without them: start and stop from min and max ± step (reversed for a negative step), coarse time cast, then `get_coord(start, stop, step, units)`.
- **Surface.** `is_range_like`, `model_dump`, `==` (pydantic), pickling. The earlier engine's P2c `CoordSummary` pyclass (`summary.rs`) is the starting point, rebuilt over native runs rather than Python objects.

### 2.9 `CoordString`

*As built:* the engine holds the labels and answers order, extremes, membership, globs and the id; the class's generic `BaseCoord` paths (order, array and sample selection, sample counts, next index, discontinuities, `approx_equal`, summaries, `align_to`) are dascore's own functions bound to the dasrust class, since they read only the public surface. `CoordSummary` is a subclass of dascore's model whose `to_coord` builds dasrust coordinates.

- **Construction.** Values normalize to U; units and step are forced to None.
- **`select`:**
  - `relative` raises;
  - None returns everything;
  - arrays: samples, bool, or values (`isin`);
  - `samples` gives a slice;
  - a range (slice or tuple) raises;
  - a compiled `re.Pattern` does `search` per value at the edge;
  - a string with `*`, `?` or `[` is a glob (`glob_to_regex`, SQLite semantics, which Rust implements);
  - otherwise an exact match.
- **Other methods.**
  - `sort` is numpy argsort at the edge;
  - `sorted` and `reverse_sorted` are lexicographic by code point;
  - `min` and `max` are lexicographic, None if empty;
  - `coord_range`, unit conversion and `update_limits` (other than `data`) raise;
  - `__getitem__` gives a scalar or `new(values=)`.

## 3. The coordinate manager

```rust
struct CoordManager { dims: Vec<Name>, scalar: bool,
                      coords: IndexMap<Name, Arc<Coord>>,   // insertion order is observable
                      dim_map: IndexMap<Name, Vec<Name>> }
```

| operation | rules (coordmanager.py) |
|---|---|
| validate (265) | Every dim has a coord; cell edges are valid; non-dim coords match their dims' lengths (no dims means any shape); dims self-associated (an `assert`). |
| `get_coord_manager(coords, dims, shape)` (1482) | A manager input returns as is, renaming dims positionally if `dims` differ and setting `scalar` from `shape == ()`. No `dims` means mapping keys whose values are not tuples. Missing dims with a shape become blanks. `_get_coord_dim_map` (1579): bare values only for dims; `(dims, value)` tuples, with `None` or `()` for none, and a new self-named dim appends; `_get_coord` returns one grid as is, re-infers a single stored run from its values, and rebuilds anything else from its dump; then `assert coord.shape == np.shape(value)`. |
| `update(**kw)` (326) | Keys `{dim}_{step,min,max}` mean `coord.update(attr=v)`. None drops. Others add or replace, through `_get_coord_dim_map`. A dim replaced by a pure translation shifts its `{dim}_start`/`_stop` edges; otherwise those edges drop. A dim whose length changed drops every coord riding it, and warns (`DASCoreWarning`) for public riders that were not replaced. Then rebuild with `get_coord_manager(out, dims, shape)`. `update_coords` is an alias. |
| `_update_grid(*dims, **kw)` (441) | Drop those dims' cell edges, then `update`. |
| `drop_associated(dim, action)` (449) | Drop non-dim, non-edge riders of `dim`; warn for public ones unless `action` is None. |
| `select` / `order` / `isel` / `select_indexers` (757–917) | Relative or samples on two coords of one dim raise. Queries group so each dim appears once per group (`_get_single_dim_kwarg_list`, ordered by sorted coord name). Each coord answers its own `select`/`order` (N-d raises with the mask hint). Selected coords re-canonicalize through `_get_coord_dim_map`. Then `positional_indexer` (`utils/indexing.py`), then `_apply_indexers` (858): riders take `coord[key]` for 1-D numeric coords with slice or position keys (an empty result is an empty stored run, not a blank); blanks reshape; others rebuild from values and keep the original where canonicalizing moved a value. An int index reduces the dim and sets `scalar` when no dims are left. Returns `(cm, array)`, with the union indexing of `_apply_union_indexers`. `select_indexers` composes indexers on the original grid (`compose_indexers`). |
| `sort(*coords, array, reverse)` (476) | Coords on several dims, or sharing a dim, raise `CoordSortError`. Already sorted returns self. Each coord's `sort` indexer applies to the array and to riders of its dim. |
| `snap(*coords, array, reverse, step, max_shift)` (555) | Sort, then each coord's `snap(warn=True)`; changed dims go through `_update_grid`. |
| `new(dims, coord_map, dim_map, **kw)` (602) | Direct rebuild (validation only). |
| `drop_coords(*names, array)` (624) | Names, or iterables of names. Dropping a dim drops its riders. A dropped dim's array axis becomes length 0 (not removed). Nothing to drop returns self. |
| `disassociate_coord(*names)` | Drop, then re-add as `(None, coord)`. A dim drops its riders unless they are named too. |
| `drop_disassociated_coords`, `drop_private_coords(array)` | Coords with `()` dims, and names starting with `_`. |
| `set_dims(old=new)` (703) | `new` must be a coord with the dim's 1-D shape; dims and every `dim_map` entry are renamed. |
| `rename_coord(**kw)` (1199) | Renaming a dim renames its cell edges too (`{new}_start`) and every association. |
| `transpose(*dims)` (1167) | `...` fills in the rest; duplicates and missing dims raise `ParameterError`; no dims means reversed; a no-op returns self. |
| `squeeze(dim)` (1241) | None means dims of length ≤ 1. Unknown or longer dims raise `CoordError`. |
| `decimate(dim=n)` (1276) | Every coord on the dim takes `index(slice(None, None, int(n)), axis)`, then `update`. Returns `(cm, slices)` with the raw `n` as the step. |
| `flip(*dims)` (1432) | 1-D only. Riders flip on that axis, and repeated names collapse. |
| `make_broadcastable_to(shape, drop_coords)` (941) | `np.broadcast_shapes`. Only blanks (or any coord, with `drop_coords`) grow, else `PatchBroadcastError`. |
| `set_units`, `convert_units`, `simplify_units` (1137–1165) | A dim's request extends to its cell edges unless they are named. Only changed coords are replaced; nothing changed returns self. |
| queries | `shape` (`(0,)` for a dimensionless non-scalar), `size`, `ndim`, `get_axis` (`CoordError`), `get_coord` (`CoordError` listing names), `get_array`, `min`, `max`, `step`, `coord_size`, `coord_range`, `keys`, `coord_shapes`, `dim_to_coord_map`, `get_coord_tuple_map`, `__getitem__`, `__getattr__` (coords as attributes), `__contains__`, `__iter__` (items) |
| `validate_data(data)` (1100) | None becomes an empty array; a shape mismatch raises `CoordDataError`. |
| `equals` / `==` (1060) | Same class; dims compared **as sets**; `scalar`; the public coord names plus the dims; `approx_equal` per coord. |
| `to_summary_dict()`, `_get_dim_summary()` | Per coord `to_summary(dims=dim_map[name])`. The flat `{dim}_min/_max/_step` uses typed nulls for missing steps. |

Cell edges are `{dim}_start` and `{dim}_stop`, held when both are present (136). They must be 1-D on `(dim,)`, the same length, the same units, monotone with the labels, and satisfy `start ≤ label < stop`.

## 4. Errors and warnings

dasrust raises dascore's own exception classes (`dascore.exceptions`). Rust returns `(kind, message)`, and `dasrust-py` maps the kind to the class. The messages of dascore's own exceptions, and the warnings dascore issues on purpose, are byte-identical to dascore's: they are the comparator's contract tier (§6). Each template is read from the function named below. Several embed `str(coord)`: the coordinate repr must therefore match too. It is built in Python from dascore's display helpers (`range_texts`, `span_text`, `rate_text`, `get_nice_text`), fed with dasrust's facts.

| class | `dascore.core.coords` | `dascore.core.coordmanager` |
|---|---|---|
| `CoordError` | `_refuse_order_missing`; `CoordSummary.to_coord` (summary); `BaseCoord._order_by_sample_array`, `BaseCoord._select_by_sample_array` (array select); `BaseCoord.order` and `NumericCoord.select` (blank query); `BaseCoord.align_to`; `BaseCoord.coord_range`; `BaseCoord.get_sample_count`; `BaseCoord._get_index` (a type without one); `BaseCoord.get_next_index` (unsorted); `_declared_step`, `_exact_coord` (declared step); `_to_tick` (ticks); `_exact_dtype` (fraction); `Grid.__post_init__` (grid); `Blank.__post_init__` (blank shape); `_union_sources`, `_check_window` (stores); `_check_grid` (grid range); `_exact_run`; `_float_run` (float sign); `_coerce_run`, `NumericCoord._validate_runs` (runs); `NumericCoord.change_length` (1-D); `NumericCoord.snap`, `NumericCoord._on_step` (snap); `NumericCoord._converted_run` (fractional units); `concat_coords`, `_check_concat`, `_check_chain` (concat); `_fill_layout` (fill); `_raise_string_coord_error`, `CoordString._validate_values` (string); `get_coord` and its nested checks | `_ensure_1d_coord` (N-d select); `_validate_cell_edges` (cell edges); `CoordManager._validate_coords` (validation); `CoordManager.__getattr__` (becomes `AttributeError`); `CoordManager.set_dims`; `CoordManager._check_multiple_relative` (relative twice); `CoordManager.get_axis`; `CoordManager.squeeze`; `CoordManager.get_coord`; `CoordManager.flip`; `_get_coord_dim_map` (coord input) |
| `ParameterError` | `_validate_new_length` (length); `BaseCoord.get_discontinuities` (kind); `BaseCoord.get_sample_count`; `BaseCoord.reduce_coord` (dim_reduce); `NumericCoord.update_limits`; `_fill_limit` (fill) | `CoordManager.transpose` |
| `ValueError` (plain) | `BaseCoord.get_next_index` (out of bounds); `NumericCoord.update_limits`, `NumericCoord._range_limits` | — |
| `IndexError`, `TypeError`, `NotImplementedError` | `NumericCoord.__getitem__` (int index); `BaseCoord.__hash__`; `BaseCoord._convert_units`, `BaseCoord.change_length` (the message prints `<class 'dascore.core.coords.NumericCoord'>`, so dasrust prints dascore's class path) | — |
| `CoordSortError`, `CoordDataError`, `PatchBroadcastError` | — | `CoordManager.sort`; `CoordManager.validate_data`; `CoordManager.make_broadcastable_to` |
| `AssertionError` | `NumericCoord._spread` (spread of constant labels) | `CoordManager._validate_coords` (dim association), `_get_coord_dim_map` (input shape) |
| warnings | `_too_many_segments` `DASCoreWarning` (too many segments), `NumericCoord.snap` `UserWarning` (snap moved > 1 step) | `_warn_dropped` `DASCoreWarning` (dropped riders), from `CoordManager.update` and `CoordManager.drop_associated` |

Rust errors are a class, a Python `str.format` template and its arguments (numbers, dtypes, the coordinate itself), so `dasrust-py` formats each value as numpy prints it and the coordinate as its repr.

**Incidental failures.** Some exceptions reach dascore's callers from Python or numpy rather than by design: `AssertionError`, `TypeError`, `OverflowError`, `ZeroDivisionError`, and numpy's ufunc refusals, which are `TypeError`s. dasrust raises the same builtin class with its own message; the text is incidental (§6). numpy's RuntimeWarnings (overflow, invalid value, divide by zero, all-NaN slices) are incidental too, and dasrust does not issue them, so it keeps no record of which of dascore's arithmetic is scalar and which is array.

**Validation errors.** dascore raises most construction errors inside a pydantic `model_validator`, so they reach the caller as `pydantic.ValidationError`, whose text embeds the constructor's input dict. dasrust raises a `ValidationError` holding dascore's error, and the errors must match. It shows no input: the input dict depends on the keyword order of each internal call site, so it is incidental (§6), and no call site is recorded.

Warnings cross from Rust as values and are emitted in Python with `skip_file_prefixes` covering dasrust and dascore. The comparator checks category, message and order, not location.

## 5. Module layout

**`crates/dasrust-core/src/`**

```
values/     dtype.rs, num.rs (numpy kinds + NEP 50), exact.rs (i128 fractions), column.rs (typed native columns, numpy casts),
            store.rs (immutable buffers under their id, byte order),
            ids/ (json.rs: Python json.dumps subset; blake.rs: H, hash_array, hash_scalar)
coords/     run.rs, exact_grid.rs, float_grid.rs, window.rs, blank.rs, numeric.rs (validation, offsets, direction, bounds, values),
            build.rs (2.1 dispatch, range, inference, declared step, released snap), index.rs (2.2),
            select.rs (2.3), change.rs (2.4), query.rs (2.5), seams.rs (discontinuities, run records, gap tolerance),
            concat.rs, units.rs (conversion plan + rebuild), identity.rs (2.7), summary.rs, string.rs, error.rs
manager/    mod.rs, build.rs (inputs, validation, cell edges), update.rs, select.rs (groups, positional indexers, riders, compose),
            reshape.rs (transpose, squeeze, drop, rename, set_dims, flip, decimate, sort, snap, broadcast), summary.rs
```

Each module tests its invariants in place:

- exact grids: labels are floors, `index_of` inverts labels, normalization keeps labels, `sliced` composes;
- `_fractional_grid` against brute force on small spans;
- fusing;
- the JSON writer against Python's escaping rules;
- the `hash_array` header.

**`crates/dasrust-py/src/`.** The public classes are pyclasses in `dasrust.core`, all `frozen`: `NumericCoord` (`coord.rs`), `CoordString` (`string.rs`) and `CoordManager` (`manager.rs`), with `get_coord`, `concat_coords` and `get_coord_manager`. Beside them:
- `edge.rs`: Python values as a coordinate reads them (units through pint, datetime-likes, dtypes, query values, percent, aggregations), converted with dascore's own helpers;
- `request.rs`: a call's keyword arguments read into the core's request, a conversion's failure deferred to where dispatch reads the argument;
- `managed.rs`: a manager's inputs (coordinate inputs, `{dim}_{attr}` keys, positional keys) and the public coordinates its entries stand for;
- `view.rs`: the dascore view (below) and conversion from dascore's objects;
- `convert.rs` (numpy in and out, scalars, dtype descriptors), `errors.rs` (kind → `dascore.exceptions` class, warnings out, and the `engine()` wrapper every engine call goes through), `py.rs` (Python callables imported once).

Stores keep their bytes in a `Held` buffer: a C-contiguous, read-only numpy array that `dasrust-py` keeps alive, so a stored run's `values` is a view of it with no copy. A store borrows only labels nothing can write: the engine's own (read-only views down to an engine buffer, as a coordinate's `sources` are; a dasrust array is no proof, as its bytes may be a caller's) or objects, whose bytes the engine never reads. Any other array is copied, a dascore coordinate's sources among them, since a store's cached order, extremes and id rest on its labels, and an array another reference holds can be written again (its flag set back on, or a view made before it was frozen); a copy costs 0.3 ms for 10^6 float64 labels (R2a). Store ids are hashed only when asked for, so labels inferred as a grid are never hashed.

**How values cross:**
- **Arrays in.** numpy arrays come in through `PyReadonlyArray`/the buffer protocol and are copied once into a `Store` at their own width, as dascore copies. Long kernels run detached from the GIL (§1.3).
- **Arrays out.** `values` exports the core value's one label buffer (§1.3) through the buffer protocol as a read-only numpy array whose `base` is the pyclass, which keeps the `Arc` alive. Every wrapper over the same `Arc` gets the same memory, and nothing is copied into `bytes` on the way. A single window returns a strided view of its store with no copy, as dascore does.
- **Scalars** cross as the numpy scalar types dascore returns. Which type is returned is part of the contract: exact int steps are Python ints, exact time steps are `timedelta64[ns]`, and float steps take the type of `step_num`.
- **`max_index_runs`** (from `dascore.config`) is passed per call wherever segments can be made.

**Python surface.** `python/dasrust` holds only what must be Python: `Patch` and `PatchMeta` (subclasses of dascore's, `processing-compat.md` §4), `CoordSummary` (a subclass of dascore's pydantic model whose `to_coord` calls the engine), and the namespaces forwarding dascore's names (`dasrust`, `dasrust.core`, `dasrust.lazy`, `dasrust.examples`, whose conversion is the engine's). ruff's C901 runs on it at max-complexity 5, with no waivers.

- **Dispatch lives in the engine.** `get_coord`, `new`, `update`, `sort`, `align_to` and `reduce_coord` branch in Rust.
- **numpy and pint work** takes the plan-and-rebuild shape `convert_units` has (§1.5): the core gives a plan, the bindings apply pint to each item, and the core rebuilds.
- **dascore's generic paths** that read only the public surface (`_get_compatible_value`, `_get_relative_values`, `_gap_tolerance`, and on `CoordString` the `BaseCoord` methods it inherits in dascore) are called on dasrust's coordinate rather than restated.

The manager builds its `coord_map` and `dim_map` mappings once, so `cm.coord_map["time"] is cm.coord_map["time"]`, as in dascore, and each coordinate's caches survive repeated access.

**The dascore view** (needed by processing; see `processing-compat.md` §1 and §4):
- `runs` as dascore `Grid`/`Labels`/`Blank` dataclasses, built by keyword, with float origins and steps in their numpy types; the dataclasses' field names are checked when `dasrust._engine` is imported, so a field dascore adds, renames or reorders fails at import rather than mislabelling;
- `sources` as read-only numpy arrays;
- `_grid`, `_partial`, `_with_runs`, `_run_offsets`, `_run_labels`, `_slice_runs` (fill_gaps and split_gaps) and `_get_index` (sel by labels, correlate);
- `model_dump(**kw)` and the repr, read from a dascore twin of the coordinate built once;
- `_identity()`;
- on the manager, `_repr_section`, which `Patch._repr_node` and `PatchMeta._repr_node` call;
- pickling through the runs and sources.

An underscore name the manager does not provide raises `AttributeError` "dascore private `_x` is not provided by dasrust", so a dascore path that reaches a missing private says which.

Docstrings are dasrust's own, short, written in Rust, each linking to dascore's API page for the full text.

## 6. Boundary test plan

Generators live in `tests/core/coord_cases.py`. They are seeded, and every case is a plain spec (`dict` of numpy values) that builds through both libraries.

| axis | values |
|---|---|
| kind and path | `start/stop/step`, `start/step/shape`, `stop/step/shape`, `start/stop/shape`, `data=` (exact inference), `data=` + `step=`, `data=` + `snap=True/False`, `runs=` + `sources=` (dump round trip), `segments=`, `shape=` only, `data=int`, `data=Quantity`, `CoordSummary(...).to_coord()` |
| family | int8/16/32/64, uint8/32/64, float32, float64, M8[ns/us/ms/s/D], m8[ns/us/s], U and S strings, object strings; NaN or NaT sprinkled in labels; big-endian copies of each numeric array |
| shape of the labels | exact grid, grid ± float jitter (inside and outside 2× the allowance), fractional-tick floors (1024 Hz in us and ns; 3/7 int steps ≥100 ticks), monotonic random, unordered random, constant, gaps (holes of 1..k steps), more holes than `max_index_runs`, 2-D |
| units | None, m, km, cm, ft, `10 m`, m/s, 1/s, degC (affine), dimensionless; time (forced to s) |
| length | 0, 1, 2, 3, 7, 100, 101, 10^5, and lengths near `count·den = 2^63` for exact grids |
| step | whole, Fraction and tuple, float (0.1, 1/3, 1e-9, 1e9), negative (reversed), zero, sub-tick (refused), int start with an uneven span |

**Operation sequences.** Each case runs a seeded chain of 1–5 operations, weighted by use, through `boundary.both`. A chain stops when both raise; when only one raises, that is the failure. Parameters come from the coordinate itself: labels, midpoints, values just outside, None and `...`, relative offsets ±, sample ints (negative, -1, past the end), value arrays, bool masks, sorted, unsorted and repeated positions, Quantity and percent bounds, timedelta bounds on time coords.

Coordinate operations:

- `select` (all modes), `order`, `[int]`, `[slice ± step]`, `[positions]`, `index(…, axis)`;
- `snap(step, max_shift, warn)`, `sort(reverse)`;
- `update(min/max/step/units/values)`, `update_limits` (each combination), `new(**kw)`, `change_length(shorter, longer, 0)`;
- `set_units`, `convert_units`, `simplify_units`;
- `align_to` (pairs built from one parent), `reduce_coord` (every name, a callable, empty, squeeze), `empty(axes)`;
- `get_sample_count`, `get_next_index` (every flag), `get_discontinuities(all/gaps, number, timedelta, Quantity, GapTolerance)`, `coord_range(extend)`;
- `concat_coords` (a parent cut at random points, with gaps, shuffled), `to_summary(dims)` then `to_coord()`.

Manager cases are built from 1–3 dims of the coordinates above. They add non-dim riders (1-D and 2-D), private `_x` coords, `{dim}_start`/`_stop` edges, disassociated coords, and scalar managers. Their chains:

- `update`: same-length and resized dims, `{dim}_min/_max/_step` keys, None, tuple forms;
- `select`/`order`/`isel`/`select_indexers`, with several coords on one dim;
- `sort`, `snap`, `transpose` (with `...`), `squeeze`, `drop_coords` with an array, the drop variants, `disassociate_coord`, `rename_coord` (dims and edges), `set_dims`, units, `decimate`, `flip`, `make_broadcastable_to`, `validate_data`, `to_summary_dict`, `equals`, `get_coord_tuple_map`, `new`, `_update_grid`, `drop_associated`.

**What is compared.** Through the D0 comparator, extended for D1. It compares in two tiers:

- **Contract**, which blocks: results, ids, dtypes, the warnings dascore issues on purpose (category, message, order), and the class and message of dascore's own exceptions (§4).
- **Incidental**, counted in a ledger the test report carries, but not blocking: the message text of `AssertionError`, `TypeError`, `OverflowError`, `ZeroDivisionError` and numpy ufunc refusals, matched by builtin class; numpy `RuntimeWarning` counts; and the input dict inside a `pydantic.ValidationError`, whose errors must still match. One entry in `docs/deviations.md` covers this tier.

On the dasrust side, any coordinate, manager, patch or spool whose class module is not dasrust's fails, so a dascore object passed through is never compared with itself. Ids derived deterministically compare exactly; consistent renaming applies only to ids from random roots, such as object-array stores: ids dascore gives differently when the call runs again.

Within the tiers:

- **Outcome**: the result, or the exception, plus warnings.
- **Coordinates**: public class name, `values` (dtype-exact, NaN-aware), `shape`, `dtype`, units string, `step` value and Python type, `step_exact`, `evenly_sampled`, `sorted`, `reverse_sorted`, `degenerate`, `min()`/`max()` values and types, `runs_count`, each segment's step and length, run kinds through the dascore view (`type(run).__name__`, `exact`), `data_id`, and `str(coord)`.
- **Indexers** returned by select, order and sort: slice objects as values (None kept), arrays dtype-exact, bool vs int.
- **Managers**: dims, `scalar`, `shape`, `coord_map` keys **in order**, `dim_map`, every coord as above, returned arrays.
- **Summaries**: every field of `model_dump()`.

**Volume.** 2,000 seeded chains per default run (well under a minute at `-n 3`), and a `--deep` mark for 100k. Every failing seed is kept as a regression case.

**Rust-side oracles** run with no Python:
- exact grids against Python-generated tables;
- `index_of(labels(k)) == k`;
- `_fractional_grid` against brute force;
- JSON and BLAKE2b vectors captured once from Python into `crates/dasrust-core/tests/vectors.json`. These are data, not copied code.

**Bench rows** (with a dascore column):
- `get_coord(data=1e6 float64 grid)`;
- `get_coord(data=1e6 labels)`;
- `select` on a 1e6 grid;
- `CoordManager.update(time=…)` on the example patch;
- `to_summary_dict()`;
- repeated `patch.get_array(dim)` on one patch;
- repeated `coord_map[name]` access.

## 7. Oddities (matched unless decided otherwise)

Each is matched within the comparator's tiers (§6): where an oddity is an incidental exception, its class is matched and its text is counted.

1. **Empty selections drop units.** `select` and `empty()` build `get_coord(data=np.empty(...))`, which carries no units, while `coord[5:5]` keeps them (`BaseCoord.empty` vs `NumericCoord.__getitem__`). Selected coords come back as blanks; riders on the same dim become empty stored runs (`CoordManager._apply_indexers`). Two kinds of empty from one call.
2. **`empty(axes)`** asserts `max(axes) <= len(self) - 1`, comparing an axis number with the length, not ndim (`BaseCoord.empty`).
3. **Equality is loose.** `==` uses `np.isclose` (rtol 1e-5, atol 1e-8), so labels near zero, like nanometre positions in metres, always match. `approx_equal` and `all_close` also treat a null in either array as matching anything. `CoordManager.__eq__` compares dims as a set, so `cm == cm.transpose()`.
4. **`update(step=s)` is silently a no-op** when `s` is within `np.isclose` of the current step (`BaseCoord.update`).
5. **Constant labels hit an `AssertionError`.** `snap()` on labels that are all equal fails `assert step > 0` (`NumericCoord._spread`).
6. **Error classes are inconsistent.** In `update_limits`, too many parameters raise `ValueError` on grids and single label runs but `ParameterError` on segments (`NumericCoord.update_limits`, `NumericCoord._range_limits`). `get_next_index` out of bounds raises plain `ValueError`, not `CoordError` (`BaseCoord.get_next_index`).
7. **Scalar riders.** `update_coords(x=(None, 5.0))`, with a Python or numpy scalar, raises `AssertionError`: the coord has shape `(1,)` and `np.shape(5.0)` is `()` (`_get_coord_dim_map`).
8. **`decimate(dim=2.0)`** slices the coords with `int(2.0)` but returns `slice(None, None, 2.0)` for the data (`CoordManager.decimate`).
9. **`get_discontinuities` on one list of labels** compares each float spacing with the median exactly, so any float jitter reports every spacing. Its docstring still describes a declared step that labels no longer carry (`BaseCoord.get_discontinuities`).
10. **`get_sample_count`** takes a negative value as `max + v` before subtracting `min`, so `-1` counts the whole span less one (`BaseCoord.get_sample_count`).
11. **Unordered `sort` and `order`** use numpy's unstable `argsort`. The order of tied labels depends on numpy's sort kernel, SIMD on x86, so dascore itself is not machine-stable there. dasrust calls the same numpy.
12. **Blank `change_length` drops the stop; blank `__getitem__` drops start and stop** (`NumericCoord.change_length`, `NumericCoord.__getitem__`).
13. **Two labels always become a grid.** `_promoted` turns any two-label window with a nonzero spacing into a grid, so a 2-sample slice of irregular labels comes back evenly sampled.
14. **`update_limits(step=...)` on labels snaps first**, moving labels with no warning (`NumericCoord.update_limits`).
15. **Time units are forced.** `units="ms"` on a datetime coordinate is replaced by `s` without a word (`BaseCoord._check_time_units`).
16. **Reserved names.** A non-dim coordinate named `{dim}_min`, `{dim}_max` or `{dim}_step` cannot be added through `update`; it is read as a limit update (`CoordManager.update`).
17. **`CoordSummary.to_coord` without exact terms** rebuilds from min, max and step with no shape, so float rounding can change the length from `len`.
18. **`select` on an unordered coord** returns int positions, but a value-array `select` returns a bool mask (`NumericCoord._select_by_mask` vs `BaseCoord._select_by_value_array`).
19. **Big-endian times read as null.** `pd.isnull` reads a datetime or timedelta array's bytes as native int64, so in a big-endian array every label whose byte-swapped value is NaT's (128 µs is one) counts as null, and `get_coord(data=...)` stores such labels rather than inferring their grid (found by the D1 chains).
20. **`degenerate` is a numpy bool** for any non-empty shape (`np.prod(shape) == 0`), a Python bool only for a 0-d one.

## 8. Open decisions

1. **Correct `docs/mvp_api.md`** to the pinned commit: `NumericCoord`, `CoordString`, `CoordSummary`, `concat_coords`; `data_id` for `fingerprint`; drop `update_data` and the public `get_slice_tuple`; add `runs_count`, `segments`, `step_exact`, `evenly_sampled`, `sorted`, `reverse_sorted`, `degenerate`, `from_labels` and `get_discontinuities`, plus `CoordManager.isel` and `select_indexers`, which the processing gate needs.
2. **Ids name dascore's classes.** dasrust hashes `dascore.core.coords.NumericCoord`/`CoordString` into `data_id`, which byte-for-byte parity requires.
3. **Families outside the core set** (bool, complex, float16, longdouble, object): proposal is stored labels with shape, values, indexing, equality and id only, other operations raising, logged in `docs/deviations.md`. The alternative is full support.
4. **Python keeps four numpy-semantics calls**: unstable `argsort` ties, N-d fancy indexing, reduction callables, compiled regex. Each is a single numpy or `re` call at the edge rather than logic. Accept, or port the numpy kernels.
5. **Repr built in Python** from dascore's display helpers, since error messages embed `str(coord)`.
6. **The oddities** in section 7: match all of them by default. Any to fix gets a deviation entry and a pinning test.

## Decided (2026-11-21)

- Ids hash dascore's class paths, for byte-for-byte parity.
- bool, complex, float16, longdouble and object coordinates are stored labels supporting values, indexing, equality and ids only. Their other operations raise. Each is logged in `docs/deviations.md` with its test.
- The four numpy-semantics calls (unstable `argsort` ties, N-d fancy indexing, reduction callables, compiled regex) and the repr stay at the Python edge, built from dascore's own functions.
- All 20 oddities in section 7 are matched. Fixing any of them is a decision for the maintainers, and each fix gets a deviation entry.

### Revised after the design review (2026-11-21)

- Stores and the label cache keep native width; labels are cached once in the core value and exported through the buffer protocol, shared by every wrapper (§1.2, §1.3, §5).
- Arguments convert before the engine call, no coordinate or manager call calls back into Python, and kernels linear in samples run detached in `engine()` on the one engine pool (§1.3).
- `align_to` intersects exact grids on one lattice arithmetically (§2.4).
- Errors and warnings compare in two tiers: incidental exception text, numpy RuntimeWarnings and the `ValidationError` input dict are counted, not blocking, and no internal call site is recorded (§4, §6).
- Python stays thin by a checked rule: conversion plus one engine call, dispatch in the engine, plan-and-rebuild for numpy and pint, C901 capped at 5 with listed waivers (§5).
- The manager builds `coord_map` and `dim_map` once; the view's pieces sit in once-cells; runs are built by keyword with their field names asserted; `_repr_section` is provided; unknown privates raise naming themselves (§5).
- The comparator fails non-dasrust classes on the dasrust side and compares deterministic ids exactly; bench rows cover repeated `get_array` and `coord_map` access (§6).
