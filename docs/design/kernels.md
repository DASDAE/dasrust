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

`Daso3Backend` is a registered `ArrayBackend` named `daso3`, `array_type` the array, `from_array` the engine's `as_array` (a daso3 array as it is; anything else through dascore's `to_numpy`, held). The `dascore.kernels` entry point `daso3` names the module, so `get_backend("daso3")` and `set_backend("daso3")` import it the first time. It is opt-in: patches and spools take it under `set_backend("daso3")`, and the default (`None`) is unchanged. That is Derrick's decision (2026-11-25): the `daso3` backend stays opt-in, and the default stays `None`.

**The namespace.** `__array_namespace__` returns one object, named `daso3` (dascore names a backend by its namespace's package, `namespace_name`). Each name forwards to numpy's over views of the daso3 arrays it is given (`Forward`), and wraps the arrays numpy makes, in tuples and lists too; dtypes and constants are numpy's; `fft` and `linalg` are namespaces of their own. The array's operators, `__getitem__` and numpy's methods (`__getattr__`) do the same, so the 61 `array_namespace` sites in dascore's processing run on numpy and hand back daso3 arrays. The array has no `__array_ufunc__`: numpy's own functions given one return numpy's arrays.

**Bridges.** At load, every dascore operation that computes (`_computes`, dascore's own classes) gets a kernel registered under `daso3`. Where the engine has no kernel it is a bridge: the kernel dascore runs for numpy data (`kernel_for("numpy")`), given a view, its result wrapped. Nothing is converted, so no `NumpyFallbackWarning`; the numpy kernel's own warnings are dascore's. Bridges are registered per class, as `kernel_for` reads each class's own registrations. An operation defined later, or outside dascore, falls back as dascore's `numpy_fallback` setting says.

**No mixing.** `backend_name` of a daso3 array is `daso3`, so dascore's `_refuse_mixed` refuses to merge or concatenate it with another library's arrays (numpy's included) with `IncompatiblePatchError`, and arithmetic takes a numpy patch in, as dascore's rules say.

**Reads under other backends.** A spool whose backend (or the one a lazy backend computes on) makes its arrays its own way, overriding `from_recipe` or `from_source`, reads each file row through dascore's reader, which hands it each stored window (`reads_its_own_way`); the index merge is skipped for it, so each member is checked as dascore checks it. Every other backend, and none, reads natively as before.

## 3. The engine's kernels (`crates/daso3-core/src/kernels`)

### Survey of crates (lead's direction, 2026-11-25)

| crate | what it offers | used for |
|---|---|---|
| arrow-rs `arrow::compute` (`arrow-arith`, `arrow-cast`, `arrow-ord`) | elementwise arithmetic and unary kernels over flat arrays, whole-array aggregates, casts, comparisons | not used for the kernels below: its aggregates have no axis, and its sums are not numpy's order, so they cannot match dascore's numpy results; kept for later elementwise chains |
| `ndarray` (+ `rayon`) | strided views, lanes along an axis, `Zip::par_for_each` | every kernel: the array as `(outer, n, inner)` around the axis, lanes in parallel on the engine pool (`pool::install`) |
| `ndarray-stats` | quantiles, histograms, summary statistics | not used: no NaN-skipping reductions in numpy's order; a median would use it |
| `rayon` | the engine's one pool | through ndarray, inside `pool::install`, the interpreter released |
| `rustfft` / `realfft` | FFTs | not used yet: no spectral kernel in K1 |
| `sci-rs` | SOS/IIR filtering, windows | not used yet: filters come after these kernels, only if they match scipy's |
| `rust-numpy` | numpy interop | the array's views (`PyArray_NewFromDescr`), dtype descriptors |

Hand-written: numpy's pairwise sum (`kernels::sum`), since a sum must be numpy's order to match it bit for bit, and the per-lane kernels (detrend, normalize, the fmax/fmin reductions), which are a few lines each over ndarray lanes.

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


Each runs on the engine's one pool once the array holds 65,536 samples or more, the interpreter released: lanes through ndarray's `Zip::par_for_each`, elementwise maps and finite checks in blocks. With a pool of one thread nothing is split (`pool::splits`): ndarray's parallel iterators would otherwise run on rayon's own global pool, every core, which is what K1's one-thread timings measured for the lane kernels. A step along an axis checks each lane finite as it reads it, while the lane is in cache, rather than in a pass of its own. Results of 4 MiB or more, and the buffers fills and jobs write, ask for huge pages (`madvise(MADV_HUGEPAGE)`), as numpy does for its arrays: their first writes fault far less often, which at one thread was most of what a lane kernel lost to numpy.

## 4. Chains pushed down

**What was considered.** Before building on the fill engine: dascore's own lazy array (`dascore.lazy`: a recipe and a chain of pending nodes, run box by box by `execute`), which runs each node's kernel in Python per box, so every operation and every box re-enters Python; dask and xarray's lazy arrays, which build a task per chunk per operation (the cost `lazy_operations.qmd` "Why not dask" names) and run Python kernels; arrow-rs's compute kernels, which are eager and have no axis model; and polars' lazy engine, which plans over tables, not N-D arrays. None runs a chain of N-D kernels in Rust in one call, so the chain is built on the engine's recipe and fill, and its steps are `kernels::ops::Step`s.

**The model.** A spool on the daso3 backend hands out a patch whose stored windows are unread as such an array, nothing read (`spool::backend::on`). A daso3 array may hold its values unmade: an origin (a recipe of stored windows, or values the engine already holds) and the engine steps chained on it (`array::pending`). An engine kernel given such an array chains its step and returns another, computing nothing; its shape follows the step, its dtype is the input's. dascore's metadata, ids and history run as for any operation, so a chained patch is the same patch an eager one is, with its values not yet made.

**When the values are made.** Asked for (numpy's buffer, `np.asarray`, a bridge, `load`, an Arrow export), the array runs its chain in one engine call: the recipe is filled into an Arrow buffer (native readers on the pool, dascore's readers on the calling thread for formats without a kernel), then the steps run with the interpreter released. Steps along one axis that keep finite data finite (detrend, demean, normalize) run fused: each lane goes through all of them in turn, a block of lanes a job on the pool. Any other step (a reduction, `standardize`) is a pass of its own over the whole array. No intermediate array reaches Python, and Python is not re-entered per operation or per lane block.

**Jobs.** Where the engine reads every member itself, a chain's leading steps that leave one axis whole (none works along it, reduces it or fits along it; the first such axis where several are, the one leaving the most steps) run in jobs along that axis (`kernels::jobs`): each job fills its slab of the recipe and runs those steps on it, on the pool, so the run holds a job's input and output per thread rather than the whole patch, and one job reads while another computes. A job is about 4 MiB of input (at least 1 MiB, and as many jobs as threads where the array allows), and each slab is two samples long at least along the cut, so a step's order of operations, which numpy reads from the axes longer than one, is the whole array's and the results are bit for bit the same. The leading steps along an axis run in place on the slab; where they are all the steps and the cut is along the first axis, the slab is filled where it lands in the output, so nothing is copied. With as many jobs as threads, a job's kernels stay on its thread (`pool::alone`): a thread waiting on its own parts would otherwise start other jobs and hold their memory too. The steps after the leading ones run on the whole result, as before. A slab the engine declines (NaN in it, say), or a member a native reader declines, drops the jobs: the whole array is filled and the chain run on it, so numpy's NaN rules and warnings are those of the whole array. A recipe with members the host reads (formats without a kernel) is filled whole, on the calling thread, as before.

Over a 1 GB DASDAE file, `detrend("time").normalize("time").mean("time")` adds 12 MB of resident memory on one thread, 54 MB on four and 207 MB on sixteen (the whole fill added 2.26 GB); `tests/test_chains.py::TestMemory` holds the four-thread run under 128 MB.

**What breaks a chain.** An operation with only a bridge kernel makes the values (one run), runs dascore's numpy kernel, and hands back values the engine holds, on which later engine kernels chain again: the chain is two runs. A step the engine declines inside a run (NaN appeared, say) runs dascore's numpy kernel there, one re-entry into Python, and the run goes on.

**Contracts.** The engine reads what each step needs from the step itself: the axis it works along (a whole-axis contract on it) and nothing else, so no halo. dascore's `chunk_contract` is not asked: it states none for detrend, normalize or standardize, which read their axis whole, and refusing them would leave nothing to chain.

**The counter.** `daso3._engine.kernel_counts()`: `computed` (steps the engine ran), `bridged` (operations run by dascore's numpy kernels), `runs` (chains run), `fills` (recipes filled), `jobs` (slabs filled and computed in jobs), `materialized` (chained arrays made), `reentries` (calls back into Python inside a run). Tests read it, with no spies.

## 5. Windows

`patch.window(...)` builds dascore's processors: `Windowed` (an operation run in each window and the windows blended) and `WindowReduce` (each window reduced). dascore's `get_metadata` plans them as for any backend; the engine replaces the per-window compute only (`kernels::windows`), as two steps that chain on pending values like any other:

- **Blend** (`Step::Blend`): one windowed axis, an engine operation along it that keeps each window's shape (detrend, demean, normalize, standardize), no analysis window, no fill, no halo. The tiling and the synthesis taper are dascore's own (`get_tile_plan`, `_span`, `_Made.of`, `Windowed._tapers`, read once when the step is made). Each lane is set into a stretch of zeros, each window's result is weighted by the taper in the data's precision and summed in window order, as dascore's `_blend` sums them, so the blend is dascore's bit for bit where the operation is (all but a linear detrend, bounded as in §3). The windowed axis must be the data's innermost, where dascore's result lies in the same order; any other goes to the bridge.
- **Window reductions** (`Step::Windows`): `mean`, `sum`, `max` and `min` named alone, with no fill, any `ends` and `align`. Each lane's running sums (or extremes) within blocks of the window's length are taken once, in float64, from the end and from the start of each block, so a window is the end of one block and the start of the next and costs two lookups however long it is (van Herk and Gil-Werman's way). The result is float64, as dascore's; extremes are exact, sums and means within the bound in `docs/deviations.md`. `std`, `median`, `reduce` and `apply` stay on their bridges.

Every other window form runs through its bridge as in K1: dascore's numpy kernel on a view, the operations inside on numpy windows. A step along an axis, a blend or a window reduction leaves the other axes whole, so a chain such as `window(time=...).detrend("time").mean("distance")` fills and blends in jobs along distance, then takes the mean: one run, `computed` 2.

`patch.rolling(...)` does not reach the engine: it is not a `PatchProcessor` (`_NumpyPatchRoller` and `_PandasPatchRoller` call numpy and pandas on `patch.data` themselves, and refuse lazy data), so no kernel can be registered for it. It is deprecated for `window(..., align="right")`, whose reductions the engine computes. Running it in the engine would need a dascore hook: `rolling` building the `WindowReduce` its deprecation note says it equals.

## 6. Python

The backend class and its entry point are the only Python added: `python/daso3/backend.py` (26 lines) and the `Array` export in `daso3/__init__.py` (1). `Patch.drop_data` moved into the engine (`patch_drop_data`, 10 lines fewer in `core/patch.py`), so `python/daso3` is 212 lines (195 before).

