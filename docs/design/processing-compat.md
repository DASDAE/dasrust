# Processing compatibility survey

How dascore's own processing (`dascore/proc`, `dascore/transform`, the `dascore/utils` helpers, the io writers and viz) can run on dasrust patches whose coordinates and coordinate manager are Rust-backed, with dascore unchanged. Source: the pinned dev commit aa861252 in `.scratch/dascore-aa861252/`.

## 0. Facts that frame the answer

- **dascore has two coordinate classes, not seven.** At aa861252, `CoordRange`, `CoordArray`, `CoordMonotonicArray`, `CoordSegmented` and `CoordPartial` are gone. `NumericCoord` holds runs (`Grid`, `Labels`, `Blank` dataclasses) and `CoordString` holds text. `fingerprint` is now `data_id`, and `update_data` is `update(values=...)`.
- **Processing is `PatchProcessor` classes.** Each `Patch` method is a two-line body, `Proc(...).run(self)`. `run` calls `patch.drop_data()`, `get_metadata(meta)`, the kernel, then `out.to_patch(result)`. The result class comes from `type(self)` (`_new_like`) and `meta._patch_type` (`to_patch`), so a `Patch` subclass stays that subclass through processing.
- **`Patch` and `PatchMeta` are plain classes; coords, the manager, attrs and summaries are pydantic models.** A Rust pyclass cannot subclass a pydantic model, but a Python class can subclass `Patch`.
- **dascore's `CoordManager` does not validate its coordinates' types.** `coord_map` uses a bare `FrozenDict` validator, and `get_coord_manager` normalizes each coordinate through `model_dump()`. A dasrust coordinate that dumps in dascore's run layout therefore becomes a dascore coordinate when dascore builds a manager from it. Nothing raises.

## 1. Touchpoints

Counted by regex over the code at the pin, skipping comments and doctest lines (`>>>`, `...`). The counts are a snapshot; the private names are kept current by a test (below).

- **A ctor**: calls of `get_coord`, `get_coord_manager`, `concat_coords`, `CoordManager(`, `NumericCoord(`, `CoordString(`, `CoordSummary(`, run classes, `from_labels`, `to_summary`, `to_coord`.
- **A ref**: other references to those class names.
- **B isinst**: `isinstance` or `issubclass` against coordinate, manager, patch, meta, attrs, summary, spool or run classes.
- **B type**: `type(x) is/==`.
- **C priv**: private attributes of those objects (names defined on their classes, plus `runs` and `sources`).
- **D pyd**: the pydantic API on objects other than the processor itself (`self.model_extra` excluded).
- **E Patch(**: patches built inside processing.
- **F new**: `.new`, `.replace`, `.to_patch`, `.drop_data`, `.update_coords`, `patch.update`.
- **F cls**: `__class__` and `type(...)`.
- **G attrs**: `PatchAttrs(`, `.from_dict`, `update_attrs`.
- **H mach**: `patch_function`, `PatchProcessor` subclasses, history, `check_patch_*`, `numpy_fallback`.
- **H help**: `get_dim_axis_value`, sampling rate, `_get_dx_or_spacing_and_axes`, alignment, merge and broadcast helpers.

### Per area

| area | A ctor | A ref | B isinst | B type | C priv | D pyd | E Patch( | F new | F cls | G attrs | H mach | H help | total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| proc (21 files) | 15 | 15 | 9 | 0 | 28 | 10 | 0 | 61 | 3 | 9 | 63 | 29 | 242 |
| transform (13) | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 25 | 0 | 4 | 17 | 18 | 72 |
| utils (49) | 17 | 13 | 32 | 1 | 45 | 19 | 9 | 47 | 11 | 9 | 26 | 29 | 258 |
| core/processor + patch_meta | 1 | 9 | 7 | 2 | 21 | 9 | 0 | 6 | 17 | 3 | 8 | 0 | 83 |
| io writer formats + io/utils | 28 | 9 | 12 | 6 | 8 | 9 | 0 | 15 | 1 | 2 | 1 | 0 | 91 |
| io readers and index | 68 | 19 | 7 | 4 | 13 | 14 | 1 | 22 | 6 | 12 | 1 | 3 | 170 |
| viz (11) | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 1 | 1 | 0 | 5 | 0 | 8 |

### Per file (total ≥ 8, readers left out)

| file | A ctor | A ref | B isinst | C priv | D pyd | E Patch( | F new | G attrs | H mach | H help | total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| utils/patch.py | 1 | 1 | 11 | 4 | 5 | 3 | 10 | 2 | 16 | 17 | 72 |
| proc/basic.py | 2 | 4 | 5 | 9 | 4 | 0 | 14 | 2 | 17 | 4 | 62 |
| proc/coords.py | 2 | 9 | 1 | 7 | 2 | 0 | 16 | 0 | 15 | 2 | 54 |
| core/processor.py | 0 | 0 | 6 | 10 | 6 | 0 | 4 | 1 | 8 | 0 | 50 |
| core/patch_meta.py | 1 | 9 | 1 | 11 | 3 | 0 | 2 | 2 | 0 | 0 | 33 |
| utils/patch_assembly.py | 6 | 5 | 0 | 6 | 1 | 2 | 3 | 1 | 1 | 4 | 29 |
| utils/array.py | 0 | 1 | 13 | 0 | 0 | 1 | 6 | 2 | 3 | 2 | 28 |
| transform/fourier.py | 7 | 0 | 0 | 0 | 0 | 0 | 10 | 4 | 4 | 2 | 27 |
| utils/indexing.py | 0 | 4 | 3 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 25 |
| io/dasdae/utils.py | 11 | 3 | 2 | 6 | 1 | 0 | 1 | 0 | 0 | 0 | 25 |
| proc/window.py | 3 | 0 | 1 | 3 | 0 | 0 | 6 | 0 | 4 | 0 | 18 |
| io/utils.py | 6 | 4 | 0 | 2 | 1 | 0 | 0 | 0 | 0 | 0 | 17 |
| proc/correlate.py | 0 | 0 | 1 | 2 | 0 | 0 | 8 | 2 | 2 | 1 | 16 |
| utils/chunk_plan.py | 8 | 0 | 1 | 4 | 0 | 0 | 2 | 0 | 0 | 0 | 15 |
| proc/resample.py | 0 | 0 | 0 | 3 | 0 | 0 | 3 | 0 | 3 | 5 | 15 |
| proc/filter.py | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 0 | 5 | 7 | 14 |
| io/prodml/utils.py | 3 | 1 | 2 | 0 | 1 | 0 | 6 | 0 | 0 | 0 | 13 |
| proc/tile_apply.py | 6 | 0 | 0 | 1 | 0 | 0 | 2 | 1 | 2 | 0 | 12 |
| transform/integrate.py | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 1 | 8 | 11 |
| proc/inventory.py | 2 | 2 | 1 | 0 | 1 | 0 | 1 | 2 | 1 | 0 | 10 |

### What the categories hold

- **Private names reached** (count): `_source` 39, `_update_grid` 12, `_grid` 11, `runs` 11, `_partial` 9, `_get_index_values` 7, `_get_compatible_value` 3, `_patch_type` 3, `_data` 2, `_run_offsets` 2, `_get_dim_summary` 2, `_metadata_equals` 2, and one each of `_with_runs`, `_select`, `_run_records`, `_get_slice_tuple`, `_get_coord_dims_tuple`, `_get_index`, `_direction`, `_samples_in`, `_new_like`, `_reattach`, `_set_state` and `_like`. `getattr` forms add `runs` ×5, `runs_count` ×3, `_data` and `_identity` (the id encoder asks every parameter for `_identity()`). `repr(patch)` also reaches the manager's `_repr_section`, from `Patch._repr_node` and `PatchMeta._repr_node`.
- **isinstance targets**:
  - `dc.Patch` ×31 (processor.py 6, utils/array.py 13, utils/patch.py 7, proc/basic.py 3, proc/correlate.py 1, utils/attrs.py 1);
  - `dc.PatchMeta` ×5;
  - `CoordManager` ×2 (proc/basic.py `update`, PatchMeta `__init__`);
  - `NumericCoord` ×3 (proc/coords.py fill, utils/indexing.py, dasdae);
  - `BaseCoord` ×1 (proc/inventory.py);
  - `Grid`/`Labels` ×5 (utils/indexing.py, proc/window.py, chunk_plan, dasdae);
  - `dc.BaseSpool` ×2;
  - `dc.PatchAttrs` ×1.
- **pydantic on dasrust-facing objects**: `attrs.model_dump` ×6, `attrs.model_copy` ×3, `PatchAttrs.model_fields` ×2, `meta.attrs.model_extra` ×1, `coord.model_dump` ×2 (arrow writer, `get_coord_manager`). Every other `model_*` in proc and transform is the processor's own `self.model_extra`.
- **Patches built inside**: `dc.Patch(` in merge and concatenate (`utils/patch.py`, `utils/patch_assembly.py`), stack, `utils/pd.py`, `utils/io.py` (xarray) and the unit probe in `utils/array.py`. None is on a gate path. All are spool or IO work that D3 and D4 take over.
- **Constructors in gate code**, 9 sites:
  - `get_coord(...)` in `transform/fourier.py` (dft, once per dim), `proc/resample.py` ×2, `proc/basic.py` (pad) ×1 and `transform/integrate.py` ×1;
  - `get_coord_manager(...)` in fourier ×2 (dft, idft);
  - `PatchAttrs(**...)` in fourier ×2 (dft, idft).
  - Outside the gate, stft, istft and tile_apply add 3 `get_coord`, 4 `get_coord_manager` and 2 `PatchAttrs(**...)`.

### The survey as a test

An AST pass over the installed dascore collects every attribute name read on objects reached from `.coords`, `coord_map[...]`, `get_coord(...)` and `_source`, and asserts that those names are a subset of what the dasrust view provides (coordinates.md §5). A pin move then prints the new names, rather than leaving them for a user to meet as an `AttributeError` on one inherited path.

## 2. The gate subset, method by method

**Every method** goes through `PatchProcessor.run` → `_run`, which touches:

- `isinstance(patch, dc.Patch)` (×6);
- `patch.drop_data()`, `meta.backend`, `patch.data` and `patch._data`;
- `check_patch_coords` (`dims`, `coords.coord_map`) and `check_patch_attrs`;
- `out.update(attrs=)`, `out.to_patch(result)` (`_patch_type`), `patch._reattach` and `_source`;
- history through `_maybe_add_history_str(attrs, ...)`;
- ids through `narrowed_data_id(attrs, source, after, patch.coords, out.coords)`, which reads `dims`, `dim_map`, `coord_map` and each coordinate's `data_id`, then `result_ids` and `attrs.update(...)`.

`meta.get_axis` is `coords.get_axis`. `meta.get_coord(name, require_sorted, require_evenly_sampled)` is `dascore.proc.get_coord`, which reads `coord_map`, `evenly_sampled`, `sorted`, `reverse_sorted`, `runs_count` and `segments[i].step`.

| method | coordinate and manager calls beyond the common path | dascore builds | private names |
|---|---|---|---|
| pass_filter | `coord_map[dim].units`; `get_dim_sampling_rate` reads `step` and `evenly_sampled` | — | — |
| decimate | `cm.decimate(dim=n)`; `_refuse_segments` reads `runs_count` and `segments`; `cm._update_grid(dim)` when filtered; `meta.new(coords=)` | — | `_update_grid` |
| resample | `get_coord(dim, sorted, even)`, `step`, `units`, `coord[0]`, `coord[1]`, `len`; `cm.drop_associated(dim, "Resampling")` (warns); `cm._update_grid(dim, dim=ndarray)`; `get_start_stop_step`; may chain Interpolate | via Interpolate | `_update_grid` |
| interpolate | `coord_map[dim].snap().values`; `cm.get_array`; iterates `dim_map` and `coord_map`; riders' `dtype`, `values`, `units` | `dc.core.get_coord(data=, snap=True)`; `dc.core.get_coord(data=, units=)` per rider | `_update_grid` |
| detrend, demean, normalize, standardize | `dims`, `get_axis` | — | — |
| taper | `get_dim_axis_value`; `_refuse_segments`; `coord.coord_range(extend=False)`; `coord.select((None, x), relative=True)` ×2 with Quantity or timedelta bounds | — | — |
| dft | `check_coords`; `get_coord(dim, even)`; `len`, `units`, `shape`; `dim_map`; `cm.disassociate_coord`; `get_coord_tuple_map`; with `pad=` the Pad path below | `get_coord(start, stop, step, units)` per dim; `get_coord_manager(mixed dict, dims)`; `PatchAttrs(**)` | Pad's |
| idft | `get_coord(x, even)`, `coord_map[x].step`, `disassociate_coord`, `get_coord_tuple_map`, `cm.select_indexers(samples=True, ...)` | `get_coord_manager(...).drop_coords(...)`, `PatchAttrs(**)` | — |
| hilbert, envelope | `get_coord(dim, even)`, `get_axis` | — | — |
| differentiate | `_refuse_segments`; `_get_dx_or_spacing_and_axes` reads `evenly_sampled`, `step` and `values` | — | — |
| integrate | as differentiate; `definite=True` adds `drop_associated(dim, None)`, `coord.update(values=)` and `cm.update(**)` | `get_coord(data=, units=)` | — |
| mean, sum, max, min, std | `get_coord(dim)`, `coord.reduce_coord(dim_reduce)`, `drop_associated(dim, None)`, `drop_coords`, `cm.update(dim=coord)`; `attrs.model_dump(exclude=..., exclude_unset=True)` → `meta.new(attrs=dict)` | `reduce_coord` builds a blank or updates values | — |
| rolling | `cm.isel(dim=slice(None, None, step))`, `cm._update_grid(dim)`, `patch.update(data, coords, attrs)` | — | `_update_grid` |
| roll | `get_coord(dim).get_sample_count(value, samples)`, `cm.isel(dim=positions)` | — | — |
| pad | `get_coord(dim, even=not samples)`, `get_sample_count`, `evenly_sampled`, `snap()`, `values`; `_grid`, `runs[0].sliced(-n, 1, total)`, `_with_runs`; `dim_map`, `coord_map`; `_update_grid(*dims, **new)` | `get_coord(data=, units=)` for padded riders | `_grid`, `runs`, `_with_runs`, `_update_grid` |
| fillna | none | — | — |
| dropna | `cm.isel(dim=positions)`, `out.new(coords=).to_patch(data)` | — | — |
| where | `isinstance(cond, dc.Patch)`, `isinstance(other, dc.PatchMeta)`, `drop_data()`; `_align_metadata` reads `check_kind` (attrs), `cm == cm`, `cm.update(x=(x, 1))`, `transpose`, `coord == coord`, `coord.align_to`, `cm.isel` | — | — |

What the gate needs from dasrust, beyond the MVP list:

- **Manager**: `isel`, `select_indexers`, `decimate`, `drop_associated`, `_update_grid`, `disassociate_coord`, `get_coord_tuple_map`, `coord_map`, `dim_map`, `dim_to_coord_map` and `coord_shapes`, plus `__eq__`, `__getitem__`, `__contains__` and `__iter__`.
- **Coordinate**: `runs`, `_grid`, `_with_runs`, `_partial`, `_identity()`, `runs_count`, `segments` and `align_to`.

The gate needs no `isinstance` check against a coordinate class. dascore's `get_coord_manager` (fourier) turns a dasrust coordinate into a dascore one through `model_dump()`, and dasrust turns it back where it enters `meta.new`.

## 3. Mechanisms

| | what breaks | maintenance | prettiness | performance | path to the dascore hook |
|---|---|---|---|---|---|
| (a) convert per call at the edge: dasrust patch → dascore patch → processor → back | nothing in processing, since dascore runs on its own objects. Lazy dasrust data reaches dascore kernels as an `__array__` object and loads. | one converter pair, needed for FiberIO and the boundary anyway, plus a wrapper per processing method (generated) | a second patch world beside the first | every call pays two conversions. Grids are cheap; label coordinates cost nothing if passed with their sources (dascore trusts ids) but cost an O(n) re-read through `get_coord_manager`. The processing rows come out slower than dascore by the conversion, so the ledger shows a regression on every processing row. | throwaway: the hook removes the wrappers |
| (b) dasrust classes subclass dascore's | `Patch` and `PatchMeta` subclass cleanly. Coordinates and managers are pydantic models: a subclass inherits fields, validators, `model_dump`, `__eq__`, `__getattr__` and `__deepcopy__` that all expect stored runs. A Rust handle behind them means overriding nearly everything, or pydantic validating twice. | high for coords and the manager; low for `Patch` | poor for coords; natural for `Patch` | pydantic construction on every coordinate | the subclasses stay as long as dascore's classes exist |
| (c) duck types, with dascore's module names rebound to dasrust at import | any module that bound a name before the rebind (`from dascore.core.coords import get_coord` in about 60 places). The rebind is global, so dascore's own patches start getting dasrust objects, and the boundary comparator's reference side stops being dascore. | a scanner test over every binding, re-run on each dascore pin | monkeypatching | no conversions | this is the hook done without permission |
| (d) a minimal hook PR to dascore | nothing | dascore carries a small provider interface | clean | no conversions | it is the hook |
| (e) **dasrust `Patch`/`PatchMeta` subclass dascore's; Rust-backed duck types for coordinates and the manager that speak dascore's model; dasrust converts whatever dascore builds where it enters dasrust** | dascore helpers that receive a dasrust coordinate and test `isinstance(x, BaseCoord)` read it as an array (`dascore.get_coord(data=coord)`, `concat_coords`, the dasdae writer). None is on a gate path. | the private surface listed above, which the survey test (§1) and the boundary tests pin; conversions only where dascore builds objects (9 gate call sites) | thin: `Patch` overrides construction only, and coordinates are dasrust's | coordinate work in Rust; conversions where dascore builds a coordinate or a manager itself (dft, idft, interpolate, pad riders). At a `get_coord_manager` site dascore dumps every coordinate of the patch, not only the new one; a cached dascore twin keeps each dump cheap (§4 item 11) | each conversion site disappears once the hook routes dascore's constructors to dasrust |

Sketch of (d), the smallest dascore change:

1. `dascore/core/provider.py` (new, about 40 lines): a `ContextVar` holding a provider with `get_coord`, `get_coord_manager` and `attrs_from_dict`. `PatchMeta._provider` is a class attribute, dascore's own by default.
2. `PatchProcessor.run` sets the context from `type(patch)._provider` (one line beside `operation_context()`).
3. `get_coord`, `get_coord_manager` and `PatchAttrs.from_dict` consult the context first (three functions, about 3 lines each). The five `PatchAttrs(**x)` call sites (fourier ×3, tile_apply, utils/attrs) become `PatchAttrs.from_dict(x)`.
4. A note documents the private names processing reaches (section 1) as the provider's interface, with no renames.

Total: one new module and about 20 changed lines. With it, dascore's constructors make dasrust objects inside a dasrust patch's operation, and the conversions in (e) go away.

## 4. Recommendation: (e)

dasrust's `Patch` and `PatchMeta` subclass dascore's and override only construction (item 2). They hold a dasrust `CoordManager`. Coordinates and the manager are dasrust's own Rust-backed classes. They expose dascore's public surface plus the private names processing reads. They present dascore's data model (runs as dascore's `Grid`/`Labels`/`Blank`, sources as read-only numpy, and a `model_dump` in dascore's layout), so dascore code can read them. Every dasrust entry point that takes a coordinate or manager converts a dascore one first. dascore itself is not modified or patched.

Ordered list of what D2 must handle:

1. **Patch classes.** `dasrust.Patch(dascore.Patch)` and `dasrust.PatchMeta(dascore.PatchMeta)`, with `_patch_type` set to `dasrust.Patch`. All 31 `isinstance(x, dc.Patch)` checks then pass, and processors return dasrust patches.
2. **Construction overrides.** `new`/`update`/`replace` (dascore's version calls dascore's `get_coord_manager` and `isinstance(coords, CoordManager)`), `drop_data`, `to_patch`, `_like` and `_new_like`. `Patch.__init__` and `PatchMeta.__init__` build their manager with dascore's `get_coord_manager` inline, so their bodies are not restated by hand. D2 measures two routes and takes one: override only `_set_state`, converting whatever manager dascore built (one conversion per construction), or add a seam to the planned dascore hook PR, where `Patch.__init__` and `PatchMeta.__init__` call `self._coord_manager(...)` and dasrust overrides that.
3. **Edge conversion in.** dascore `NumericCoord`/`CoordString`/`CoordManager` → dasrust, read from `runs` and `sources` without rehashing. It applies in `get_coord`, `get_coord_manager`, `CoordManager.update`/`_update_grid`/`new` and `Patch.new`. Gate sites: fourier (dft, idft) ×5, resample and interpolate ×2, pad ×1, integrate ×1.
4. **The dascore view.** On coordinates: `runs` (dascore dataclasses built by keyword, their `dataclasses.fields` names asserted at import), `sources`, `_grid`, `_partial`, `_with_runs(runs)`, `model_dump()` in dascore's field layout from a dascore twin built once, and `_identity()` returning `("coord", data_id)`. The pieces sit in once-cells (coordinates.md §5). An unknown underscore name raises "dascore private `_x` is not provided by dasrust".
5. **Private manager methods.** `_update_grid`, `drop_associated`, `isel`, `select_indexers`, `decimate`, `_get_dim_summary`, `_get_coord_dims_tuple`, and `_repr_section` for `repr`.
6. **Private coordinate methods** reached outside the gate (sel/isel helpers, window, chunk_plan): `_get_index_values`, `_get_compatible_value`, `_run_offsets`, `_direction`, `_samples_in`, `_get_slice_tuple`, `_run_records` and `_get_index`. They are measured, not blocking.
7. **Attrs.** Keep dascore's `PatchAttrs` inside dasrust patches at first (see decisions). The `model_dump`/`model_copy`/`from_dict`/`update`/history touchpoints then work unchanged.
8. **Writers.** `write` converts the patch to dascore objects once, then calls dascore's writer. The dasdae writer's `isinstance(coord, NumericCoord)` and `Grid` checks then see dascore objects. Writing is IO-bound, so this costs nothing that matters.
9. **viz.** Public API only (`get_coord`, `get_array`, `evenly_sampled`, `sorted`, `step`, `values`, `runs` through `get_gap_edges`). It runs on (e) as is; measure it.
10. **Spool-side builders** (`dc.Patch(...)` in merge, concatenate and stack, `concat_coords` on dasrust coordinates): D3 implements these in dasrust, and any left over convert their result at the edge.
11. **`get_coord_manager` sites.** dft and idft (and stft, istft and tile_apply outside the gate) pass every coordinate of the patch to dascore's `get_coord_manager`, which keeps a coordinate untouched only when it is a dascore `BaseCoord` with a grid and otherwise rebuilds it from `model_dump`. The cached twin keeps each dump cheap. Bench rows measure the cost: `dft` then `idft` on the example patch and on a patch with six coordinates. Whether `get_coord_tuple_map` returns the twins themselves, so dascore's short-circuit applies, is decided after that measurement, since it would hand dascore coordinates to users.
12. **Provenance.** dasrust's namespace forwards to dascore the names it does not define. A checked-in list classifies each forwarded name at the pin: "pure" names (units, exceptions, config, constants) are forwarded, and "producers" (anything returning patches, spools, coordinates or managers) are implemented, wrapped or raise. A test fails on an unclassified name. The comparator fails any coordinate, manager, patch or spool on the dasrust side whose class module is not dasrust's (coordinates.md §6).

## 5. Processing kernels: dasrust as an array backend

Direction (Derrick's idea, 2026-11-21; confirmed or revised when D2 starts): dasrust writes no patch processor of its own. It plugs Rust kernels into dascore's processor as an array backend.

**The seam at the pin.** dascore's `PatchProcessor` already splits an operation in two:
- `get_metadata(meta)` derives the output metadata and a kernel plan from metadata alone. On a dasrust patch this runs on dasrust coordinates through mechanism (e).
- The compute is found by `PatchProcessor.kernel_for(meta._kernel_key, name)`, where the key is `backend_name(patch._data)` and the name that of the patch's backend, if it has one. Kernels come from `register_kernel(cls, backend)`, and `_load_kernel_plugin` loads the `dascore.kernels` entry points named for a backend the first time a patch of that backend is processed.

So dasrust needs no change in dascore for this route.

**How dasrust uses it.**
1. **The array.** Patch data is a dasrust array over Arrow buffers, eager or lazy, with `__array_namespace__`. dascore names a backend by its namespace's top-level package, so the backend is `dasrust`. `patch.data` returns that array, as dascore's `Patch.data` already returns lazy and dask arrays. numpy reads it without a copy through the buffer protocol. It is read-only, as dascore's patch arrays are.
2. **Rust kernels.** dasrust's `pyproject.toml` declares a `dascore.kernels` entry point named `dasrust`. Loading it registers a kernel for each operation that has one in Rust. A kernel takes `(processor, data, **plan)` with the plan dascore derived, runs in the engine with the GIL released on the one pool, and returns a dasrust array.
3. **Lazy chains.** On the default `lazy[dasrust]` backend a kernel adds a node to the engine's recipe instead of computing, using the processor's `chunk_contract` and `halo`. A processing chain then runs inside the fill engine's chunk jobs (`lazy-and-readers.md` §4.1). Fresh file reads under `lazy` or `lazy[X]`, where X is another backend, use that lazy backend's `ArrayBackend.from_source` / `from_recipe` constructors and hold dascore's `LazyArray` and `Recipe`. dascore records the processors and `dascore._lazy.execute.compute` hands each supported run to X's `run_chain`; joins use dascore's lazy joins. Existing engine arrays passed to `Patch.set_backend` keep the behavior recorded in `docs/deviations.md`.
4. **Everything else.** At plugin load, every processor without a Rust kernel gets a bridge kernel: a numpy view in, dascore's own `numpy_kernel` (or `kernel`), and the result wrapped back as a dasrust array. No `NumpyFallbackWarning` is raised, and warnings match dascore's. A processor defined after the load (out of tree) falls back as dascore's `numpy_fallback` setting says.

**What follows.**
- dasrust has no processor classes, and `PatchProcessor` stays dascore's: the MVP defers it because it runs unchanged.
- The gate subset first passes on bridge kernels. Rust kernels then replace bridges one at a time, each kept only when its ledger row beats dascore's numpy kernel on the same patch.
- Metadata stays single-sourced in dascore's `get_metadata`. dasrust reimplements compute only, never the metadata rules.

**Staging (decided at D2's start, 2026-11-21).** D2 keeps the numpy backend: `patch.data` fills and returns a read-only ndarray, as `lazy-and-readers.md` §3.2 says, so the gate subset runs on dascore's numpy kernels unchanged. Phase K then switches patch data to the dasrust array. That switch needs more than kernels: dascore's processing calls `array_namespace(data)` at 61 sites, so `__array_namespace__` has to return a namespace that serves those calls. It forwards each function to numpy over a zero-copy view. K lands that namespace and the bridge kernels together, passes the gate subset on them, and only then adds Rust kernels.

**Since #1737 (the pin).** dasrust's own array backend for K is a registered `ArrayBackend`, named `dasrust`, whose kernels are registered under that name through the `dascore.kernels` entry point of the same name; `kernel_for(_kernel_key, name)` asks a kernel registered under the backend's name first, and an operation with none runs what the array runs anyway, with no warning. The cheapest shape is #1737's `Numba` example, a subclass of `NumpyBackend`: its arrays stay NumPy's (or the engine's `LazyArray`, which counts as what it loads to), so the no-mixing rule never meets a third library, the 61 `array_namespace` sites see numpy, and the bridge kernels are not needed. What K needs from it: `from_source` making the engine's `LazyArray` of a stored window, as the unregistered reader backend does now; Rust kernels registered under `dasrust`; and a decision on where patches state it, since a patch of a backend states it as `Patch.backend` where dascore's of no backend states `None` (only under `set_backend("dasrust")`, or everywhere with the comparator taught to pair it with `None`).

**Open.**
- **The data type (settled).** `patch.data` is array-like. From dascore 1.0 on, its docs say it is not guaranteed to be a numpy array (Derrick, 2026-11-21). A dasrust array there is therefore within dascore's contract, not a deviation. Code that needs numpy calls `np.asarray(patch.data)`, which costs no copy here.
- **The backend's name.** It is `dasrust`, from the namespace package. Calling it `arrow` would need a one-line dascore change letting an array name its own backend.
- **Subclasses.** `kernel_for` reads each class's own registrations, so a Rust kernel registered on a parent processor does not answer for a subclass. Bridges are registered per class for the same reason.

## Decisions for Derrick

- **Mechanism (e), with no change to dascore.** The hook in (d) waits until the plan's later step, and it removes conversion sites rather than reworking dasrust.
- **ABC registration is not needed** for the gate: no gate path tests a coordinate class. If a later path needs it, the only route that does not modify dascore is registering dasrust classes as virtual subclasses of dascore's pydantic models. pydantic's metaclass short-circuits `isinstance` unless the instance has `__pydantic_decorators__`, so it would also need a fake attribute; verify before relying on it. The recommendation is not to.
- **Attrs in D2.** Plan says "Rust coordinates and attrs". Proposal: D2 keeps dascore's `PatchAttrs` and moves attrs to Rust when D3's relation needs typed scalars, since attrs carry most of the pydantic touchpoints.
- **`docs/mvp_api.md` is stale for the pinned commit.**
  - Coordinate types are `NumericCoord`, `CoordString` and `CoordSummary`, plus `concat_coords`.
  - `fingerprint` becomes `data_id`, `update_data` becomes `update(values=)`, and `get_slice_tuple` is private (`_get_slice_tuple`).
  - Proposal: correct the list and add `runs_count`, `segments`, `step_exact`, `evenly_sampled`, `sorted`, `reverse_sorted`, `get_discontinuities`, `from_labels`, and the manager's `isel` and `select_indexers` (which the gate needs).
- **Identity of a manager passed as a parameter.** `patch.update(coords=cm)` outside an operation hashes the manager as dascore's `$model` tagged `CoordManager`, a tag derived from the class's module. A dasrust class would be tagged `dasrust:CoordManager`, so the id would differ. Proposal: dasrust computes that payload itself in D2 rather than through dascore's encoder.
- **Pickle-format writes** would pickle dasrust classes, which plain dascore cannot read back. Point 8 (convert before writing) avoids that. Confirm that writes should always produce dascore objects.

## Decided (2026-11-21)

- Mechanism (e). dascore is neither changed nor patched at import. The dascore view (the private names processing reads) lives in one Python module of dasrust, so it can go once dascore offers a public coordinate interface or the hook in (d).
- Attrs stay dascore's `PatchAttrs` in D2 and move to Rust when D3's relation needs typed scalars.
- A manager passed as an operation parameter hashes with dascore's payload and tag, computed by dasrust.
- `write` converts to dascore objects once, then calls dascore's writer.

### Revised after the design review (2026-11-21)

- The private-name survey is a test over the installed dascore (§1).
- The view builds runs by keyword with their field names asserted, provides `_repr_section`, keeps its pieces in once-cells, and raises on unknown privates by name (§4 items 4–5).
- Patch construction does not restate `__init__`: D2 measures `_set_state` alone against a seam in the hook PR and takes one (§4 item 2).
- `get_coord_manager` sites get bench rows; returning twins from `get_coord_tuple_map` waits for them (§3, §4 item 11).
- Forwarded names are classified pure or producer, and the comparator checks provenance (§4 item 12).

### Revised for D2c (2026-11-21)

Derrick: dascore may change on a dev-based branch. The hooks are on a local hooks branch (`daso3-hooks-5` since dev 4da98a87), which dasrust pins, all in `dascore/core/provider.py`:
- **A provider** (sketch (d)): `Provider(get_coord, get_coord_manager, lazy_array)`, set as `PatchMeta._provider`; `lazy_array` is the array `Patch.__init__` makes of a recipe. `PatchProcessor.run` makes the patch class's provider active, and dascore's `get_coord` and `get_coord_manager` hand their arguments to the active one, so an operation on a dasrust patch builds dasrust's objects. `attrs_from_dict` is not taken: attrs stay dascore's (D2).
- **The construction seam** (item 2): `Patch.__init__`, `PatchMeta.__init__` and `update` build their manager through `PatchMeta._coord_manager`, with the class's provider active. dasrust overrides construction nowhere; only `drop_data`, which names dascore's `PatchMeta`, stays.
- **Registries for type checks**: `NumericCoordLike` and `CoordManagerLike` (ABCs, dascore's classes registered) are what the constructors' dims checks, `split_gaps` and `_fill_layout` ask; dasrust registers its classes.
- **Identity**: a registered manager is encoded as dascore's `CoordManager`, so `pin_id` and managers as parameters get dascore's ids.

The conversion sites of item 3 and the twin cost of item 11 are gone: dascore builds no dascore object on a dasrust path. Conversion in stays for dascore objects a user hands dasrust. The dascore view now lives in the bindings (`coordinates.md` §5).

### Revised for D2d (2026-11-21)

A fifth registry on `daso3-hooks`, in `dascore/core/provider.py`: `LazyArrayLike` (dascore's `LazyArray` registered), asked by `core/patch.py:_is_lazy` and by `utils/misc.py:_apply_union_indexers`, which keeps a registered lazy window rather than converting it with `asarray`. dasrust registers its `LazyArray`, so `load` reads a dasrust lazy patch and the select family's kernels compose on it unread (`lazy-and-readers.md` §3.2).

### Revised for P4 (2026-11-25)

dascore's registered array backends (#1737) replace none of the hooks: a backend says how a read or `set_backend` makes a patch's array, not which classes stand for dascore's coordinates, managers and lazy arrays, and a patch of a backend states it as `Patch.backend`, where a dasrust patch must state none, as dascore's of no backend does. One hook on `daso3-hooks-5` extends the backends instead: `ArrayBackend.from_source(source)`, which a read under a backend hands each stored window. Its default makes the window a `Recipe` and hands that to `from_recipe`, as dascore did; dasrust reads non-native files under an unregistered backend whose `from_source` makes the engine's `LazyArray` of the window, so no dascore recipe is built and dropped per read. And `LazyArrayLike`'s reach grows by one site: `Patch.set_backend` with a backend reads a registered lazy array first, as NumPy's read late, so a dasrust lazy patch put on a backend is what dascore's patch read into memory becomes (dascore's own backend would neither own it nor state itself).

### Revised for P5 (2026-11-26)

dascore dev holds the interfaces (#1755, `dascore/core/interfaces.py`) and the hooks branch the provider (#1756), which replace the registries and the five provider commits above. The engine registers dasrust's coordinates, manager and lazy array with `BaseNumericCoord`, `BaseStringCoord`, `BaseCoordManager` and `BaseLazyArray` when it is imported, and `dasrust.Spool` subclasses `BaseSpool` and the namespace mixin, borrowing dascore's display, so no stub stands for a verb dasrust lacks. dascore's `get_coord(data=...)` and `get_coord_manager` rebuild a dasrust coordinate as dascore's from its `model_dump`; dasrust's rebuild another package's from its `model_dump` likewise, and convert dascore's own through the view. DASDAE writers tag a coordinate by its kind, so a dasrust patch writes the file a dascore patch does. `dascore.core.coords.BaseCoord` is now the interface; the generic bodies dasrust borrows live on the private `_CoordModel`.


### Revised for P7 (2026-11-27)

dascore dev holds every hook dasrust used: the provider (#1756), the readers (#1764), `ArrayBackend.from_source` (#1765) and the one-element range fix (#1766). dasrust pins dascore dev 15645889d, which includes the public API freeze (#1795) and the extension tier's second round (#1796); no hooks branch is pinned. The readers dascore merged leave the default snap and the ids' stamp to dascore (`lazy-and-readers.md` §5.4, §6). Since 2026-12-18 dasrust pins the release 1.0.0b1 (dev d36b3e18) from PyPI instead.
