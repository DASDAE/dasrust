# K: the daso3 array, its backend and the engine's kernels

Phase K (brief K1, 2026-11-25) makes patch data an Arrow-backed array, registers it as dascore's `daso3` array backend, and computes the common operations in Rust. dascore's `PatchProcessor` stays dascore's: `get_metadata` derives every result's metadata and the kernel's plan, and daso3 reimplements compute only (`processing-compat.md` §5).

## 1. The array (`daso3.Array`, `crates/daso3-py/src/array`)

**Layout.** One arrow-rs `Buffer` holds the bytes; a shape, byte strides and the offset of the first element lay them out, as numpy lays out an array (`daso3_core::kernels::dense::Dense`). The dtype is numpy's descriptor, so every dtype a reader makes is held as it is, records and datetimes included; object arrays are refused (their samples are references the engine does not own).

- **From numpy, no copy.** A numpy array's bytes become the buffer through `Buffer::from_custom_allocation`, the array kept alive as the allocation's owner and made read-only. Bytes another array can still write (a writable base, or a writable buffer behind it) are copied first, since the engine reads them with the interpreter released. Views (a `select`, a transpose) keep their strides, so nothing is copied to wrap a kernel's result or a view.
- **numpy reads it in place** through the buffer protocol (`__getbuffer__`, read-only, strided), and through `__array__` for the dtypes a buffer cannot spell (datetimes, records), which hands numpy a view with the array as its base.
- **Arrow reads it** through the PyCapsule interface (`__arrow_c_array__`): one axis is a primitive array; more axes are a fixed-shape tensor array (`arrow.fixed_shape_tensor`), one tensor of the other axes per sample of the first.

**Why a flat buffer with a shape, exported as a tensor.** The two choices were a flat buffer plus a shape, or the FixedShapeTensor extension type as the storage. The tensor type's storage is a `FixedSizeList` whose child is exactly the flat C-ordered buffer, so the export costs nothing for native C-ordered data, and it carries the shape to an Arrow reader, which a bare flat array loses. Holding the buffer flat with strides, rather than as tensor storage, keeps numpy's views: a selection or transpose stays a view, which the tensor type (C-order only) cannot express. The export lays out a copy only where Arrow needs one: strided or byte-swapped values are made C-ordered and native, and booleans are packed into Arrow's bits (numpy holds a byte each). Arrow has no complex, record or `datetime64[D]` type, so those are refused with a `TypeError` naming the dtype. The extension metadata is written by hand (`{"shape": [...]}`): the crate's `FixedShapeTensor` writes `"dim_names": null`, which readers refuse where the spec has the key absent.

**dtype coverage.** What dascore's readers make: bool, int8–64, uint8–64, float16/32/64, complex64/128, big-endian variants of those, and datetime64/timedelta64. All read through numpy; all but complex read through Arrow.

## 2. The backend (`python/daso3/backend.py`)

`Daso3Backend` is a registered `ArrayBackend` named `daso3`, `array_type` the array, `from_array` the engine's `as_array` (a daso3 array as it is; anything else through dascore's `to_numpy`, held). The `dascore.kernels` entry point `daso3` names the module, so `get_backend("daso3")` and `set_backend("daso3")` import it the first time. It is a daso3 spool's default (Derrick, 2026-11-26, replacing the opt-in of 2026-11-25): every patch a daso3 spool hands out is of it, and `set_backend` chooses another or none (§8).

**The namespace.** `__array_namespace__` returns one object, named `daso3` (dascore names a backend by its namespace's package, `namespace_name`). Each name forwards to numpy's over views of the daso3 arrays it is given (`Forward`), and wraps the arrays numpy makes, in tuples and lists too; dtypes and constants are numpy's; `fft` and `linalg` are namespaces of their own. The array's operators, `__getitem__` and numpy's methods (`__getattr__`) do the same, so the 61 `array_namespace` sites in dascore's processing run on numpy and hand back daso3 arrays. The array has no `__array_ufunc__`: numpy's own functions given one return numpy's arrays.

**Bridges.** At load, every dascore operation that computes (`_computes`, dascore's own classes) gets a kernel registered under `daso3`. Where the engine has no kernel it is a bridge: the kernel dascore runs for numpy data (`kernel_for("numpy")`), given a view, its result wrapped. Nothing is converted, so no `NumpyFallbackWarning`; the numpy kernel's own warnings are dascore's. Bridges are registered per class, as `kernel_for` reads each class's own registrations. An operation defined later, or outside dascore, falls back as dascore's `numpy_fallback` setting says.

**No mixing.** `backend_name` of a daso3 array is `daso3`, so dascore's `_refuse_mixed` refuses to merge or concatenate it with another library's arrays with `IncompatiblePatchError`, and arithmetic takes a numpy patch of no backend in, as dascore's rules say. §8 has the rule for numpy data meeting a daso3 patch.

**Reads under other backends.** A spool whose backend (or the one a lazy backend computes on) makes its arrays its own way, overriding `from_recipe` or `from_source`, reads each file row through dascore's reader, which hands it each stored window (`reads_its_own_way`); the index merge is skipped for it, so each member is checked as dascore checks it. Every other backend, and none, reads natively as before.

## 3. The engine's kernels (`crates/daso3-core/src/kernels`)

### Survey of crates (lead's direction, 2026-11-25)

| crate | what it offers | used for |
|---|---|---|
| arrow-rs `arrow::compute` (`arrow-arith`, `arrow-cast`, `arrow-ord`) | elementwise arithmetic and unary kernels over flat arrays, whole-array aggregates, casts, comparisons | not used for the kernels below: its aggregates have no axis, and its sums are not numpy's order, so they cannot match dascore's numpy results; kept for later elementwise chains |
| `ndarray` (+ `rayon`) | strided views, lanes along an axis, `Zip::par_for_each` | every kernel: the array as `(outer, n, inner)` around the axis, lanes in parallel on the engine pool (`pool::install`) |
| `ndarray-stats` | quantiles, histograms, summary statistics | not used: no NaN-skipping reductions in numpy's order; a median would use it |
| `rayon` | the engine's one pool | through ndarray, inside `pool::install`, the interpreter released |
| `rustfft` / `realfft` | FFTs | the transforms (K3, `kernels::spectral`): realfft's real-to-complex and complex-to-real FFTs over rustfft's, rustfft's complex inverse; planned once a run, their scratch reused lane after lane |
| `sci-rs` | SOS/IIR filtering, windows | vetted for `pass_filter` (K3) and not used: licence MIT or Apache-2.0 (fine); last release 0.4.1 on 2024-11-22, two years back, its fixes since unreleased; 22 crates with `alloc` alone (nalgebra 0.33 and simba, kalmanfilt, lstsq, gaussfilt, itertools, and ndarray 0.16 beside the engine's 0.17) for a recurrence of three lines; its `sosfiltfilt` is up to 4,132 epsilons times the lane's largest magnitude from scipy's (8 sections, float32), its start states solved in the data's precision by `lfilter_zi`'s closed form where scipy solves them in float64. Its `sosfilt` from scipy's start states is scipy's bit for bit, but works a lane at a time into new vectors |
| `rust-numpy` | numpy interop | the array's views (`PyArray_NewFromDescr`), dtype descriptors |

Hand-written: numpy's pairwise sum (`kernels::sum`), since a sum must be numpy's order to match it bit for bit, the per-lane kernels (detrend, normalize, the fmax/fmin reductions), which are a few lines each over ndarray lanes, and the second-order sections of `pass_filter` (`kernels::filter`, above).

### What each computes

Each kernel takes `(processor, data, **plan)`, the plan dascore's `get_metadata` derived, and computes float32 and float64 data. It declines data holding NaN or infinity (and a result an overflow made non-finite where numpy's next step would skip it, or where scipy's fit stays finite), which then run dascore's numpy kernel through the bridge, so numpy's NaN rules and warnings stay numpy's. `max` and `min` are the exception: they skip NaN and take infinities in their one pass, as `fmax`/`fmin` do, and decline only a lane of NaN alone, which numpy warns of. Other dtypes (integers, which dascore's kernels promote) go to the bridge.

**numpy's order.** A sum matches numpy's bit for bit only in numpy's order: pairwise (blocks of 128, eight running sums, numpy's `pairwise_sum`) along an axis that is innermost in memory (the smallest stride of the axes longer than one, either direction), in the axis's own order; else in order from the first sample, a row into the next. numpy takes that from the strides, not from the axis's place, so the kernels work on the data's own strides (a transposed patch sums its time lanes pairwise, as numpy does; a flipped one sums them pairwise from the logical first) and lay their results out as the input is (numpy's order K), so what reads a result next follows numpy's order again (`kernels::sum::Order`). The order is that of the K-order copy numpy's NaN reductions make. Views whose samples share bytes (a broadcast, a sliding window) go to the bridge: numpy's kernels decide their order by the copies they make, which differ by kernel. A broadcast of a writable array is copied when it is wrapped, and its sums may then differ from dascore's in the last place. An extreme across the rows of a C-ordered array runs a row into the next; where a lane's extreme is zero it keeps the first zero's sign.

| operation | engine step | match |
|---|---|---|
| `demean`, `detrend(type="constant")` | the lane's mean taken out: numpy's pairwise sum along the innermost axis, in order across rows, divided in float64 (`_divide_by_count`) | bit for bit |
| `standardize` | `(x - mean) / std`, std as `nanvar` with ddof 0 | bit for bit |
| `normalize` (`l1`, `l2`, `max`, `bit`, no window) | the norm as dascore's `_normalize_kernel`, a zero norm read as one | bit for bit |
| `mean`, `sum`, `std` (each axis in turn, kept or dropped) | numpy's `nanmean`, `nansum`, `nanstd` order | bit for bit |
| `max`, `min` | numpy's `fmax`/`fmin` reduction in one pass over memory in order: 32 running extremes along a contiguous lane (in AVX2 where the processor has it, as numpy's loops choose their vectors when they run), a running row across rows (four rows a pass, rows cut into runs on the pool); NaN skipped | bit for bit (a lane holding both +0 and -0 may give the other zero, as numpy's SIMD order can) |
| `detrend` (linear) | the least-squares line fitted in float64 about the lane's middle, closed form | within 16 epsilons of the dtype times the lane's largest magnitude of scipy's `lstsq` fit |
| `pass_filter` | dascore's sections (`_get_sos`, float32 for float32 data) run as scipy's `sosfilt` runs them, each operation in its order: from rest (`zerophase=False`), or forward and back from scipy's own start states (`sosfilt_zi`, asked of scipy when the step is made) over its odd extension, as `sosfiltfilt` does. Eight lanes run side by side, their samples interleaved, so each step of the recurrence is one vector operation over the lanes; the result lies as scipy's (the other axes in order, the filtered one innermost). A lane no longer than the extension, data of another precision than the sections, and sections scipy refuses are scipy's | bit for bit |
| `hilbert`, `envelope` | scipy's analytic signal: the lane's real FFT (realfft), the negative frequencies zeroed and the positive doubled, the inverse complex FFT (rustfft) times 1/n; the envelope its magnitude. complex64 from float32, as scipy's FFTs keep single precision | within the FFT bound below |
| `dft` (one axis, `output="FFT"`) | dascore's plan: `Pad`'s zeros along the axis, the real FFT (one-sided where `real`, else filled with the first half's conjugates, as scipy fills a real input's), times the step in the data's precision, centred (`fftshift`) where two-sided | within the FFT bound |
| `differentiate` (order 2, one axis, any step) | numpy's `gradient` with second-order ends, of every `step`-th sample in turn; in float64 where dascore hands numpy a float64 step (a datetime coordinate's), as numpy widens float32 data by it, else in the data's float | bit for bit |
| `integrate` (one axis) | the trapezoids between neighbours, each operation numpy's in its precision: summed in turn from zero (`cumsum`), or all at once (`trapezoid`'s sum, in numpy's order, the axis kept at length one; float64 for float32 data where the step is a float64, as numpy's result is) | bit for bit |
| `decimate` (`"iir"`, or no filter) | scipy's anti-aliasing filter (an order-8 Chebyshev I lowpass designed by scipy in the data's float when the step is made) run as `pass_filter` runs it, then every factor-th sample; with no filter, every factor-th sample copied | bit for bit |
| `taper`, `roll`, `abs` | each end sample times dascore's ramp in float64, rounded to the data's float, as numpy scales a float32 copy; `numpy.roll`'s shift; the magnitude | bit for bit |
| `fillna` | NaN, and infinities where asked, replaced by the value cast to the data's float; data with nothing to fill handed back as they are and as they lie (so dascore records nothing for values already made, as for its own kernel) | bit for bit |
| `where` (a condition of the data's shape, aligned already; a Python number or a patch of the data's float) | the data where the condition holds, the other elsewhere: float64 for a Python number, which numpy reads as a float64 array of no axes; laid out as numpy's iterator lays it (order K over the operands: the axes they order alike kept so, C order where they conflict) | bit for bit |
| `velocity_to_strain_rate` (order 2) | `differentiate`'s gradient along distance of every `step_multiple / 2`-th sample, the step times the spacing, as dascore's `_strided_diff` runs numpy's | bit for bit |
| `velocity_to_strain_rate_edgeless` | the difference of samples `step_multiple` apart along distance in the data's float, divided by the gauge length (a float64 step, so float32 data become float64, as numpy's do), in one pass over the input's layout, its finite check in it (`Step::Staggered`, K6) | bit for bit |
| `convert_units`, `simplify_units`, `radians_to_strain` | the products and sums with scalars in turn (`(x * m1 + add) * m2`; `x * factor`; `x * const * factor`), each numpy's in its precision: a Python number in the data's float, a float64 scalar in float64 from there on, so float32 data become float64 as numpy's do; one pass, its finite check in it | bit for bit |
| `idft` (one axis) | dascore's plan: divided by the step (times its reciprocal, as numpy divides by a real promoted to complex), uncentred where two-sided, cut or padded with zeros to the size it states, the inverse FFT (realfft's complex-to-real, the imaginary parts a real signal's spectrum lacks ignored as scipy ignores them, or rustfft's) times 1/size, trimmed of `dft`'s padding | within the FFT bound |


The transforms agree with scipy's within 4 epsilons of the dtype times log2 of the transform's length times the largest magnitude in each lane of dascore's result (measured at most 1.3; for an `idft` trimmed of padding, of the lane before the trim): rustfft and scipy's pocketfft split a transform into different butterflies. Their results lie in C order, as scipy's. The engine reads lanes strided in memory (an axis not innermost) and writes them back a block of 64 at a time, a sample of each in turn, and faults a new strided output in a stretch a thread first, as every task writes across all of its pages. Transforms along several axes, `dft`'s amplitude and density outputs, and spectra of float32 data one-sided or along any axis but the last stay scipy's: pocketfft runs eight float32 lanes in one vector where rustfft runs one lane at a time, and there the engine's was no quicker at one thread (1.00-1.01 one-sided, 1.10 along distance). A magnitude is the root of the sum of squares, `hypot` where that sum overflows or falls below the normal numbers.

**Which run on values already made.** A step that only copies or scales samples (`taper`, `roll`, `abs`, `decimate` with no filter, a single product such as `simplify_units`) is no quicker than numpy's kernel on values already made (1.0-1.3 of its time at one thread, `Step::eager`), so the engine runs it only as a step of a chain, where it saves running the chain in two; values already made run numpy's kernel through the bridge. Along lanes strided in memory (along distance of a distance-by-time patch) a derivative, a taper and a roll run a row at a time (`kernels::rows`, K5): each output row made from the input rows it needs, read in memory's order as numpy's whole-array slices read them, each sample computed as the lane kernels compute it, so bit for bit. A lane at a time they took 1.5-1.8 times numpy's time for a derivative and 3.5-4.4 for a taper or a roll at one thread; a row at a time a derivative along distance takes 0.56-0.81 (0.42-0.60 at sixteen threads), and a taper or a roll ties with splitting the chain at it (1.00). A definite integral's strided lanes are still numpy's (1.2 of its time for float64). The row loops are ndarray's `Zip` over the rows (no crate does numpy's gradient by rows), a few lines each. `abs`, `fillna`, `roll`, `where` and an unfiltered `decimate` take NaN and infinities as numpy does, which warns of none of them; the others decline them as above. The FIR filter of `decimate` (scipy's polyphase `upfirdn`, whose sums run in its own order), `differentiate` of other orders (findiff), `differentiate` and `integrate` along several axes or along a coordinate's values, `where` whose operands dascore aligns, `pad`, `dropna`, `resample` and `interpolate` stay dascore's numpy kernels. `pad` lost even inside a chain (1.25 of the chain split at it, at one thread): its slab is copied once more into the jobs' output.

**Allocation** (Derrick, 2026-11-26): the engine owns it. A kernel added from K5 on runs in place or writes into an output the engine hands it (a mutable view of the output's shape: `rows::along`, `Arith::into`), never allocating its result; scratch it needs inside is its own. Kernels from before keep allocating their results until buffer reuse needs them not to.

Each runs on the engine's one pool once the array holds 65,536 samples or more, the interpreter released: lanes through ndarray's `Zip::par_for_each`, elementwise maps and finite checks in blocks. With a pool of one thread nothing is split (`pool::splits`): ndarray's parallel iterators would otherwise run on rayon's own global pool, every core, which is what K1's one-thread timings measured for the lane kernels. A step along an axis checks each lane finite as it reads it, while the lane is in cache, rather than in a pass of its own. Results of 4 MiB or more, and the buffers fills and jobs write, ask for huge pages (`madvise(MADV_HUGEPAGE)`), as numpy does for its arrays: their first writes fault far less often, which at one thread was most of what a lane kernel lost to numpy. Results come zeroed from the system (fresh pages) rather than written with zeros first.

## 4. Chains pushed down

**What was considered.** Before building on the fill engine: dascore's own lazy array (`dascore.lazy`: a recipe and a chain of pending nodes, run box by box by `execute`), which runs each node's kernel in Python per box, so every operation and every box re-enters Python; dask and xarray's lazy arrays, which build a task per chunk per operation (the cost `lazy_operations.qmd` "Why not dask" names) and run Python kernels; arrow-rs's compute kernels, which are eager and have no axis model; and polars' lazy engine, which plans over tables, not N-D arrays. None runs a chain of N-D kernels in Rust in one call, so the chain is built on the engine's recipe and fill, and its steps are `kernels::ops::Step`s.

**The model.** A spool on the daso3 backend hands out a patch whose stored windows are unread as such an array, nothing read (`spool::backend::on`). A daso3 array may hold its values unmade: an origin (a recipe of stored windows, or values the engine already holds) and the engine steps chained on it (`array::pending`). An engine kernel given such an array chains its step and returns another, computing nothing; its shape and dtype follow the step (float64 for the reductions of windows, complex for a spectrum, real again for its inverse or an envelope). dascore's metadata, ids and history run as for any operation, so a chained patch is the same patch an eager one is, with its values not yet made.

**When the values are made.** Asked for (numpy's buffer, `np.asarray`, a bridge, `load`, an Arrow export), the array runs its chain in one engine call: the recipe is filled into an Arrow buffer (native readers on the pool, dascore's readers on the calling thread for formats without a kernel), then the steps run with the interpreter released. Steps along one axis that keep finite data finite (detrend, demean, normalize) run fused: each lane goes through all of them in turn, a block of lanes a job on the pool. Any other step (a reduction, `standardize`, a filter) is a pass of its own over the whole array. No intermediate array reaches Python, and Python is not re-entered per operation or per lane block.

**Jobs.** Where the engine reads every member itself, a chain's leading steps that leave one axis whole (none works along it, reduces it or fits along it; the first such axis where several are, the one leaving the most steps) run in jobs along that axis (`kernels::jobs`): each job fills its slab of the recipe and runs those steps on it, on the pool, so the run holds a job's input and output per thread rather than the whole patch, and one job reads while another computes. A job is about 4 MiB of input (at least 1 MiB, and as many jobs as threads where the array allows), and each slab is two samples long at least along the cut, so a step's order of operations, which numpy reads from the axes longer than one, is the whole array's and the results are bit for bit the same. The leading steps along an axis, and steps on each sample alone (`abs`, `fillna`), run in place on the slab; steps that cut or take samples along another axis (`decimate`, a definite integral) run on what the slab became. Where the leading steps are all the steps and the cut is along the first axis, the slab is filled where it lands in the output, so nothing is copied. With as many jobs as threads, a job's kernels stay on its thread (`pool::alone`): a thread waiting on its own parts would otherwise start other jobs and hold their memory too. The steps after the leading ones run on the whole result, as before. A slab the engine declines (NaN in it, say), or a member a native reader declines, drops the jobs: the whole array is filled and the chain run on it, so numpy's NaN rules and warnings are those of the whole array. A recipe with members the host reads (formats without a kernel) is filled whole, on the calling thread, as before. So is a chain with a filter along any axis but the innermost, a decimation's included: its result lies as scipy's (the filtered axis innermost), which a reduction after it reads in that order, and the jobs' output is C-ordered. `where` reads a condition of the whole array, so the leading steps end before it.

Over a 1 GB DASDAE file, `detrend("time").normalize("time").mean("time")` adds 12 MB of resident memory on one thread, 54 MB on four and 207 MB on sixteen (the whole fill added 2.26 GB). Over 256 MB it adds 11 MB on one thread, 23 MB on two, 49 MB on four and 181 MB on sixteen; `tests/test_chains.py::TestMemory` holds the two-thread run over 256 MB under 32 MB, an eighth of the file, which a whole fill (over twice the file) cannot meet.

**What breaks a chain.** An operation with only a bridge kernel makes the values (one run), runs dascore's numpy kernel, and hands back values the engine holds, on which later engine kernels chain again: the chain is two runs. `dropna` is one: which labels it keeps depends on the values, and dascore's `reconcile` builds the patch's coordinates from them, so the chain before it runs for dascore's kernel to find them, and the steps after it chain on the values it kept (handed back pending with the kept labels) and run again. A `where` condition computed from the chained patch itself (`p.where(p > 0)`) makes that patch's values to compare them, a run of its own. A step the engine declines inside a run (NaN appeared, say) runs dascore's numpy kernel there, one re-entry into Python, and the run goes on.

**Contracts.** The engine reads what each step needs from the step itself: the axis it works along (a whole-axis contract on it) and nothing else, so no halo. dascore's `chunk_contract` is not asked: it states none for detrend, normalize or standardize, which read their axis whole, and refusing them would leave nothing to chain.

**The counter.** `daso3._engine.kernel_counts()`: `computed` (steps the engine ran), `bridged` (operations run by dascore's numpy kernels), `runs` (chains run), `fills` (recipes filled), `jobs` (slabs filled and computed in jobs), `materialized` (chained arrays made), `reentries` (calls back into Python inside a run). Tests read it, with no spies.

## 5. Windows

`patch.window(...)` builds dascore's processors: `Windowed` (an operation run in each window and the windows blended) and `WindowReduce` (each window reduced). dascore's `get_metadata` plans them as for any backend; the engine replaces the per-window compute only (`kernels::windows`), as two steps that chain on pending values like any other:

- **Blend** (`Step::Blend`): one windowed axis, an engine operation along it that keeps each window's shape (detrend, demean, normalize, standardize), no analysis window, no fill, no halo. The tiling and the synthesis taper are dascore's own (`get_tile_plan`, `_span`, `_Made.of`, `Windowed._tapers`, read once when the step is made). Each lane is set into a stretch of zeros, each window's result is weighted by the taper in the data's precision and summed in window order, as dascore's `_blend` sums them, and the result is laid out as dascore's (the other axes in order, the windowed one innermost), so the blend is dascore's bit for bit where the operation is (all but a linear detrend, bounded as in §3), and so are the sums after it. The windowed axis must be the data's innermost, where numpy reads each window in the order the engine does; any other goes to the bridge.
- **Window reductions** (`Step::Windows`): `max` and `min`, and `mean` and `sum` of a window at every sample (a step of one), named alone, with no fill, any `ends` and `align`. Each lane's running sums (or extremes) within blocks of the window's length are taken once, in float64, from the end and from the start of each block, so a window is the end of one block and the start of the next and costs two lookups however long it is (van Herk and Gil-Werman's way). Sums of float64 data carry each addition's rounding (Neumaier's), the two runs of a block side by side so neither waits on the other; float32 data, summed in float64, need none. A lane whose samples could sum past the data's dtype is numpy's, as numpy's sums could overflow where these do not. The result is float64, as dascore's, laid out as dascore's numpy kernel lays it out (as the windows it reduces where every output is a complete window, else C order); extremes are exact, sums and means within the bound in `docs/deviations.md`. Stepped sums and means stay on their bridge: numpy sums a few samples a window faster than the runs are taken (1.25 of dascore's time at one thread for float64). `std`, `median`, `reduce` and `apply` stay on their bridges.

Every other window form runs through its bridge as in K1: dascore's numpy kernel on a view, the operations inside on numpy windows. A step along an axis, a blend or a window reduction leaves the other axes whole, so a chain such as `window(time=...).detrend("time").mean("distance")` fills and blends in jobs along distance, then takes the mean: one run, `computed` 2.

`patch.rolling(...)` does not reach the engine: it is not a `PatchProcessor` (`_NumpyPatchRoller` and `_PandasPatchRoller` call numpy and pandas on `patch.data` themselves, and refuse lazy data), so no kernel can be registered for it. It is deprecated for `window(..., align="right")`, whose reductions the engine computes. Running it in the engine would need a dascore hook: `rolling` building the `WindowReduce` its deprecation note says it equals.

## 6. Python

The backend class and its entry point are the only Python added: `python/daso3/backend.py` (26 lines) and the `Array` export in `daso3/__init__.py` (1). `Patch.drop_data` moved into the engine (`patch_drop_data`, 10 lines fewer in `core/patch.py`), so `python/daso3` is 212 lines (195 before).

## 7. Every dascore operation (K5 inventory)

Every public `PatchProcessor` class of dascore's at the pin (103: 79 in `dascore/proc`, 24 in `dascore/transform`; `dascore/core/processor.py` defines only the base), with what the daso3 backend runs for it. Marks:

- **kernel (done)**: the engine computes it (§3, §5);
- **kernel (to do)**: the engine could compute it, and should, in the order below;
- **pass-through**: metadata only, or a view, with no copy: the array is handed on as it is (a view of unread values composes on the recipe, §8);
- **bridge**: dascore's numpy kernel on a view, its result wrapped without a copy, for one of the reasons stated. "Not feasible" means no established crate and too large to hand-write for what it buys, or it loses at one thread and saves no chain split, or its cost is Python-side metadata work, not compute.

**Order of the to-do rows.** By how often a processing chain uses an operation, then by cost per sample, dearest first. A chain over raw DAS data starts by converting what the data are (strain rate from velocity, strain from phase, units), then resamples, mutes and smooths; spectral analyses (whitening, correlation, slope filters, STFTs) end their chains, as their results are spectra or lags; reductions end them too. Uses in dascore's own guides and recipes (`docs/`, outside the API pages) bear the order out where they count: `whiten` 6, `fill_gaps` 6, `slope_filter` 4, `correlate` 4, `convert_units` 4, `velocity_to_strain_rate` 2 and `_edgeless` 3, `median_filter`, `savgol_filter`, `gaussian_filter`, `hampel_filter`, `interpolate` and `median` 2 each, `resample` and `stft` 1, against `select` 76, `pass_filter` 33, `detrend` 15, `dft` 8 and `taper` and `decimate` 7 each, which the engine computes. Each batch is a family, in this order.

### kernel (done): 29

| operation | class | note |
|---|---|---|
| `mean`, `sum`, `max`, `min`, `std` | `Mean`, `Sum`, `Max`, `Min`, `Std` | §3 |
| `detrend`, `demean`, `standardize`, `normalize` | `Detrend`, `Demean`, `Standardize`, `Normalize` | §3 |
| `pass_filter`, `decimate` | `PassFilter`, `Decimate` | §3; `decimate`'s FIR stays scipy's |
| `dft`, `idft`, `hilbert`, `envelope` | `Dft`, `Idft`, `Hilbert`, `Envelope` | §3 |
| `differentiate`, `integrate` | `Differentiate`, `Integrate` | §3; strided lanes a row at a time (batch 1), but a definite integral's |
| `taper`, `roll`, `abs`, `fillna`, `where` | `Taper`, `Roll`, `Abs`, `Fillna`, `Where` | §3; strided `taper` and `roll` a row at a time (batch 1) |
| `velocity_to_strain_rate` (order 2) | `VelocityToStrainRate` | batch 1 |
| `velocity_to_strain_rate_edgeless` | `VelocityToStrainRateEdgeless` | batch 1's last row (K6) |
| `convert_units`, `simplify_units`, `radians_to_strain` | `ConvertUnits`, `SimplifyUnits`, `RadiansToStrain` | batch 1; one product a chain step only |
| `window(...)` blends and reductions | `Windowed`, `WindowReduce` | §5 |

### kernel (to do): 44 classes, in order (batch 1 done: rows 1, 2 and 4 in K5, row 3 in K6)

| # | batch (family) | operations (class) | the engine's work |
|---|---|---|---|
| 1 | 1, differences and conversions | `velocity_to_strain_rate` (`VelocityToStrainRate`, order 2) | `differentiate`'s gradient along distance, strided lanes |
| 2 | 1 | strided lanes of `differentiate`, `taper`, `roll`, definite `integrate` | rows in memory's order, as numpy's whole-array slices read them |
| 3 | 1 | `velocity_to_strain_rate_edgeless` (`VelocityToStrainRateEdgeless`) | the difference of two shifted views over the gauge length |
| 4 | 1 | `convert_units`, `simplify_units`, `radians_to_strain` (`ConvertUnits`, `SimplifyUnits`, `RadiansToStrain`) | an affine map or a scale, as a chain step |
| 5 | 2, resampling | `resample` (`Resample`) | scipy's FFT resample (realfft), then its interpolation where the new step is not exact |
| 6 | 2 | `interpolate` (`Interpolate`) | linear interpolation per lane |
| 7 | 2 | `pad` (`Pad`) | the jobs' output laid out padded, so a chain copies once |
| 8 | 3, envelopes | `taper_range`, `line_mute`, `slope_mute`, `pow_coord` (`TaperRange`, `LineMute`, `SlopeMute`, `PowCoord`) | the data times an envelope dascore builds |
| 9 | 4, smoothing | `median_filter` (`MedianFilter`) | a running median per window (selection), ndimage's modes |
| 10 | 4 | `hampel_filter` (`HampelFilter`) | running median and median absolute deviation |
| 11 | 4 | `savgol_filter`, `gaussian_filter`, `sobel_filter` (`SavgolFilter`, `GaussianFilter`, `SobelFilter`) | ndimage's `correlate1d` per axis with scipy's weights, in its order |
| 12 | 4 | `notch_filter` (`NotchFilter`) | scipy's `filtfilt` of (b, a): `lfilter`'s recurrence from `lfilter_zi` over the odd extension |
| 13 | 4 | `wiener_filter` (`WienerFilter`) | local mean and variance in windows |
| 14 | 5, spectral | `whiten` (`Whiten`) | the FFT, an amplitude envelope, the inverse |
| 15 | 5 | `slope_filter` (`SlopeFilter`) | the 2-D FFT, a mask, the inverse |
| 16 | 5 | `correlate`, `correlate_shift` (`Correlate`, `CorrelateShift`) | products of spectra and the inverse, the lags rolled |
| 17 | 5 | `stft`, `istft` (`Stft`, `Istft`) | windowed FFTs and their overlap-add |
| 18 | 5 | `fbe` and the seven spectral descriptors (`Fbe`, `MedianFrequency`, `SpectralCentroid`, `SpectralEntropy`, `SpectralFlatness`, `SpectralKurtosis`, `SpectralPeakAmplitude`, `SpectralPeakFrequency`) | power spectra reduced per lane |
| 19 | 5 | `phase_weighted_stack` (`PhaseWeightedStack`) | `hilbert`'s analytic signal, the phases' mean |
| 20 | 6, reductions | `median`, `demedian` (`Median`, `Demedian`) | numpy's `nanmedian` by selection (exact) |
| 21 | 6 | `any`, `all`, `first`, `last`, `aggregate`, `idxmax`, `idxmin` (`AnyTrue`, `AllTrue`, `First`, `Last`, `Aggregate`, `Idxmax`, `Idxmin`) | per-lane reductions and arg-extremes |
| 22 | 7, detection | `stalta`, `kurtosis` (`Stalta`, `Kurtosis`) | running means; the recursive kurtosis |
| 23 | 7 | `angle`, `imag`, `conj`, `real` of complex data (`Angle`, `Imag`, `Conj`, `Real`) | elementwise over a spectrum, as steps of a spectral chain (real data: pass-through or zeros) |

### pass-through: 19

| operations (class) | why |
|---|---|
| `rename_coords`, `update_coords`, `drop_coords`, `set_units`, `add_distance_to`, `coords_from_df`, `enrich` (`RenameCoords`, `UpdateCoords`, `DropCoords`, `SetUnits`, `AddDistanceTo`, `CoordsFromDf`, `Enrich`) | metadata only: no kernel, the array handed on |
| `select`, `unselect`, `order`, `isel`, `sel`, `transpose`, `squeeze`, `append_dims` (`Select`, `Unselect`, `Order`, `Isel`, `Sel`, `Transpose`, `Squeeze`, `AppendDims`) | a view of the values; of unread values, composed on the recipe (§8) |
| `make_broadcastable_to`, `drop_private_coords`, `flip` (`MakeBroadcastableTo`, `DropPrivateCoords`, `Flip`) | numpy's broadcast, slice or reversed view, wrapped without a copy |
| `Impulsed` (dascore's wrapper of an operation over cut data) | runs its operation's own daso3 kernel |

### bridge: 11

| operations (class) | reason |
|---|---|
| `fill_gaps` (`FillGaps`) | Python-side metadata work: the gaps' layout is planned from the coordinates; the compute is block copies numpy makes at memory speed |
| `align_to_coord` (`AlignToCoord`) | Python-side metadata work: each channel's shift is planned from the coordinates; the compute is shifted copies |
| `sort_coords`, `snap_coords` (`SortCoords`, `SnapCoords`) | Python-side metadata work: the order is the coordinates'; the data take numpy's gather by those keys |
| `dropna` (`Dropna`) | the values decide the labels, which dascore's `reconcile` builds in Python; it ends a chain (§4) |
| `full` (`Full`) | saves no chain split (it reads no data) and loses at one thread: a fill numpy makes at memory speed |
| `tile_apply`, `reassemble` (`TileApply`, `Reassemble`) | run a user's Python function per tile: nothing for the engine to compute |
| `adaptive_spectral_filter` (`AdaptiveSpectralFilter`) | no established crate, too large to hand-write for what it buys: batched short-time spectra weighted by their own power and overlap-added, with dascore's optional numba engine |
| `tau_p` (`TauP`) | no established crate, too large to hand-write for what it buys: dascore's numba slant stack over slownesses |
| `dispersion_phase_shift` (`DispersionPhaseShift`) | no established crate, too large to hand-write for what it buys: a phase-shift dispersion image over velocities and frequencies |

## 8. The default backend for a daso3 spool (K5)

Derrick (2026-11-26): the daso3 backend is a daso3 spool's default. A spool over files (a directory, a file, an index) is on daso3's backend (`daso3.Spool`'s `_backend`), so every patch it hands out (indexing, iteration, `chunk`, `select`, `load` and the rest) holds a daso3 array without `set_backend`: unread values of its recipe, nothing read until asked. `spool.backend` says so. `set_backend` still chooses: another backend, or `None`, which hands patches out as their readers return them (daso3's lazy array, read once when asked for), the opt-out. Views of a spool, unions and pickles keep the backend it is on, none included.

A spool of patches (`dc.spool([patch, ...])`) hands each back as it was given, as dascore's does (the patch itself, so `dc.spool([p])[0] is p`): a patch built by hand from a numpy array stays numpy's, and one a file spool handed out stays daso3's. It is on daso3's backend where every patch it was given is (so `dc.spool(list(files)) == files`, as in dascore), else on none; its `set_backend` puts them on a backend, as dascore's does.

**Sticky.** A patch's operations give patches of its backend (dascore's `_new_like` makes their data the backend's arrays): an engine kernel's result is a daso3 array; a bridged one's numpy result is wrapped over its bytes without a copy, and a writable base that only the result holds (what a kernel sliced its result from) is made read-only rather than copied; a metadata-only operation hands the same array on. A view of unread values (`select`, `unselect`, `order`, `isel`, `sel`, `transpose`, `squeeze`, `append_dims`) is taken of daso3's lazy array of the recipe, which composes it, so it reads nothing, as on the opt-out path; the steps after it chain on the recipe it composed.

**numpy's own machinery on daso3 patches.** dascore converts a non-numpy patch to numpy, with a `NumpyFallbackWarning` (or a refusal, as its `numpy_fallback` setting says), wherever numpy computes for it: numpy's functions on a patch (`np.sum(patch)`), ufuncs the array API cannot spell (integer data, options), and its fills onto a grid. A daso3 array is numpy's memory, so daso3 hands dascore numpy views there instead (`viewed.rs`): the patch's operators, `__array_ufunc__`, `__array_function__` and `__bool__`, and a spool's fills onto a grid, run dascore's code on patches of numpy views of the daso3 patches among their operands (no copy, of no backend), and a result whose first patch was daso3's is put back on daso3's backend, wrapped. Writers and conversions get numpy views likewise (xarray keeps a daso3 array as a duck array, which the netCDF writer refuses), each hand-off made once, by the code that gives the array away: `daso3.write` and the methods the `io` namespaces of daso3's patch and spool take from dascore's (`write`, `to_dataframe`, `to_obspy`) are given a patch of numpy views, or a spool handing its patches out on numpy's backend as the writer reads them (`viewed_namespace`); daso3's own conversions are not wrapped: `patch_to_xarray` hands xarray a numpy view of the array, and `spool_to_xarray` reads each segment through its output's lazy array on no backend, a block per member, as dascore's reads its own source.

**numpy data meeting a daso3 patch.** dascore never mixes array libraries. daso3's rule: numpy data meeting a daso3 patch are taken in, so a daso3 spool's user meets no error or warning dascore would not give where dascore mixes nothing.
- An operator or numpy function between a daso3 patch and numpy data (a patch of no backend, one set to numpy, an array) runs on numpy views of both; the result is daso3's where a daso3 patch comes first, as dascore gives a result the first patch's backend, and numpy's otherwise.
- numpy operands of operations (`where(other=...)`, `correlate(other=...)`) are read by the kernels in place.
- A join (`chunk`, `concatenate`) of members some of which hold daso3 arrays takes those of no backend in, wrapped without a copy.
- A patch of another array library (dask, jax) still meets dascore's refusal (`IncompatiblePatchError`).

Wrapping a numpy array makes it read-only, as dascore's `Patch.data` is to be treated ("an immutable n-dimensional array").

## 9. Where a long chain spends its time (K5)

The lead's measured step (2026-11-26): the eight-step flow `fillna(0).detrend("time", type="constant").taper(time=0.05).pass_filter(time=(1, 100)).decimate(time=2).differentiate("time").abs().mean("distance")` over a 40 MB DASDAE file (500 x 20,000 float32), lazy, in jobs along distance, light mode. `perf` is not open to users on this box (`perf_event_paranoid` 4), so timers: the chain cut after each step (each prefix's values made), page faults from `getrusage`, and the same run with glibc told to keep freed memory (`MALLOC_MMAP_THRESHOLD_`, `MALLOC_TRIM_THRESHOLD_`), which stands for buffers reused across allocations (`.scratch/timing-k5/profile.py`, `flow.py`, `profile_*.json`, `alloc-ab.txt`).

| share | 1 thread (105-114 ms) | 16 threads (39-45 ms) |
|---|---|---|
| allocation and page faults (kept heap against default, two interleaved runs) | 5-10% (100-103 ms against 105-114); 3-4 faults a run, huge pages | none (38.7-39.6 against 39.0) |
| filter recurrences (`pass_filter` 33 ms, `decimate`'s filter and take 40 ms) | about 64% | about 47% |
| memory passes: the fill (13 ms), `fillna`, `detrend`, `taper`, `differentiate`, `abs` (4-5 ms each) and the whole-array `mean` (9 ms) | about 36%, all but the mean on job slabs | about 55% (fill 11 ms, the passes 3-5 ms each) |

Outcome: no change. Allocation and faults stay under about 10% (at most 10% in one run at one thread, none at sixteen), so buffers are not reused yet; the engine owning allocation (§3) leaves room for it. The whole-array part is the mean alone (about 8% at one thread): every other step runs on a job's slab, so widening lane fusion would not cut a pass over memory there; the recurrences of the two filters are the cost, and they are compute.
