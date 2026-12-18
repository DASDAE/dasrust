# MVP API

This is the slice of dascore dev's public API that dasrust implements, with each part matching dascore at the boundary. Everything else in `dasrust`'s namespace comes from dascore unchanged. A test reads this list and asserts that each name under "Implemented by dasrust" exists on the dasrust class and is not inherited from dascore; the run methods belong to dascore's dataclasses and are checked through the dascore view.

## Implemented by dasrust

**Top level**
- `spool`, `read`, `scan`, `scan_to_df`, `get_format`
- `Patch`, `Spool`, `PatchAttrs`, `PatchSummary`; `BaseSpool` is dascore's interface, which dasrust's `Spool` subclasses.
- `CoordManager`, `get_coord`, `get_coord_manager`
- `get_example_patch`, `get_example_spool`: these return dasrust objects.
- The modules `core.coords`, with dasrust's coordinate names in place of dascore's and the rest forwarded, and `core.spool`.

**Coordinates: all of them**
- Types, as at the pinned release: `NumericCoord` (built from `Grid`, `Labels` and `Blank` runs), `CoordString`, `CoordSummary`, plus `get_coord` and `concat_coords`.
- Coordinate methods: `select`, `snap`, `sort`, `order`, `update`, `update_limits`, `change_length`, `align_to`, `reduce_coord`, `convert_units`, `set_units`, `simplify_units`, `get_sample_count`, `get_next_index`, `get_discontinuities`, `index`, `coord_range`, `min`, `max`, `empty`, `new`, `approx_equal`, `from_labels`, `to_summary`.
- The pydantic API (Derrick, 2026-11-26): `model_dump`, `model_dump_json` and `model_copy` on coordinates and managers, `CoordManager.model_validate`, and assignment refused as frozen, each through the dascore twin: data as dascore's, a coordinate or manager as dasrust's.
- Coordinate properties: `values`, `data`, `data_id`, `units`, `unit_str`, `step`, `step_exact`, `size`, `ndim`, `segments`, `runs_count`, `evenly_sampled`, `sorted`, `reverse_sorted`, `degenerate`.
- Run methods, on the `Grid` and `Labels` runs a coordinate's `runs` gives (dascore's dataclasses, built by the dascore view, coordinates.md §5): `Grid.resized`, `Grid.sliced`, `Grid.index_of`, `Grid.canonical`, `Grid.labels`, `Grid.end_ticks`, `Grid.ideal_origin`, `Grid.exact`, `Labels.window`.
- `CoordManager`: `isel`, `select_indexers`, `coord_map`, `dim_map`, `dim_to_coord_map` and `coord_shapes`, which the processing gate needs. Then every public method: `select`, `order`, `update`, `update_coords`, `new`, `drop_coords`, `drop_private_coords`, `drop_disassociated_coords`, `disassociate_coord`, `rename_coord`, `set_dims`, `set_units`, `convert_units`, `simplify_units`, `transpose`, `squeeze`, `flip`, `sort`, `snap`, `decimate`, `get_coord`, `get_array`, `get_axis`, `get_coord_tuple_map`, `coord_range`, `coord_size`, `min`, `max`, `step`, `keys`, `equals`, `make_broadcastable_to`, `validate_data`, `to_summary_dict`.

**Patch core**
- Construction: from data, coords, dims and attrs.
- Properties: `data`, `coords`, `dims`, `attrs`, `shape`, `ndim`, `size`, `dtype`.
- Methods: `new`, `update`, `update_attrs`, `update_coords`, `select`, `unselect`, `transpose`, `squeeze`, `append_dims`, `rename_coords`, `set_dims`, `set_units`, `convert_units`, `simplify_units`, `drop_coords`, `drop_private_coords`, `sort_coords`, `snap_coords`, `flip`, `order`, `get_coord`, `get_array`, `get_axis`, `coords_from_df`, `make_broadcastable_to`, `equals`, `get_patch_name`, `__repr__`.

**Processing from dascore: the gate subset.** These run from dascore's own code on dasrust patches, and their boundary tests must pass. Their compute dispatches through dascore's kernel registry to dasrust's array backend: bridge kernels first, then Rust kernels where measured faster (`docs/design/processing-compat.md` §5).
- `pass_filter`, `decimate`, `resample`, `interpolate`, `detrend`, `demean`, `taper`, `normalize`, `standardize`;
- `dft`, `idft`, `hilbert`, `envelope`, `differentiate`, `integrate`;
- `mean`, `sum`, `max`, `min`, `std`, `rolling`, `roll`, `pad`, `fillna`, `dropna`, `where`.

The other processing methods are attached too and measured. Failures are listed, not blocked on.

**Lazy arrays**
- Patch data can be a lazy array: numpy-like `shape`, `dtype`, slicing and `__array__`.
- Spools and reads produce lazy patches that fill through the engine.

**Spool**
- Construction: `spool(path | list of paths | patch | list of patches | spool, index=None, **kwargs)`: an index path (a directory indexed there, or with no directory the index opened read-only), and a path's `snap`, `file_format` and `file_version`.
- Methods: `select` (explicit windows too), `unselect`, `chunk`, `chunk_plan` (the plan `chunk` makes, as dascore's ChunkPlan; CP1), `cut` (by explicit windows or an annotation set's features; Derrick, 2026-11-27), `update`, `sort`, `get_contents`, `get_gaps`, `get_coverage`, `concatenate`, `get_patch_names`, `map`, `stack` (dascore's stacking, its patch dasrust's; CP1), `split`, `iterate`, `load`, `load_coords`, `get_registered_namespaces`, `get_unread_sources`, `set_backend`, `snap_coords`, `fill_gaps`, `attach_inventory`, `remove_inventory`, `enrich`, `expand_by` and `conform_to_inventory` (Derrick, 2026-11-27), with `select` and `unselect` judging what an inventory states, its attrs and along the fiber, and the properties `unresolved_coords`, `backend` and `indexer`.
- Indexer: a directory spool's, over dasrust's index, with dascore's public members (its paths and decode, update, first update and close).
- Protocol: `len`, iteration, indexing by int or slice, and `+` (union).

**Backends**, dascore's model at the pin (#1737):
- A backend is a registered `dascore.backends.ArrayBackend`: a `name`, an `array_type`, and options, which are its fields. A name is a registered backend with its default options (`"numpy"`, `"lazy"`, or one another package registers), and `"lazy[<name>]"` names a lazy backend computing on another.
- `Patch.backend` and `Spool.backend` return the backend object or `None`, and `set_backend` takes a backend, a name or `None`.
- `None` is the default and changes nothing: a spool of no backend hands out what its readers return, and a patch of none holds the array it was given.
- A patch of a backend holds that backend's arrays: data given to it, and what its operations make, are made the backend's own.
- Array libraries are not mixed: patches whose arrays are of different libraries are not merged, concatenated, stacked or added (`IncompatiblePatchError`), and spools whose backends make different libraries' arrays are not added. A spool set to a backend puts the members it joins on that backend first.
- A lazy patch counts as what it loads to.

dasrust is in that model as the `dasrust` backend, and a spool over files is on `lazy[dasrust]` until it is set otherwise (Derrick, 2026-11-26): each patch it hands out holds its stored windows unread, an operation chains its step on them in the engine, and it states `lazy[dasrust]` until it is loaded, then `dasrust`. A file spool set to `"lazy"` or `"lazy[X]"` for X other than dasrust hands out dascore's lazy arrays, whose recorded processing runs through X's `run_chain` when loaded. `"dasrust"` or any other backend in memory reads each patch onto it, and `None` hands patches out as their readers return them. Setting the backend of an existing engine array keeps the conversion behavior in `docs/deviations.md`. On the default path, files without a native kernel are read through dascore's readers under an unregistered NumPy backend whose `ArrayBackend.from_source` (the hook P4 added) makes the engine's `LazyArray` of each stored window, so no dascore recipe is built.

**IO**
- `read`, `scan`, `scan_to_df` and `get_format` for every format, natively where a kernel exists and through dascore's FiberIO otherwise.
- `write` through dascore's writers.
- `io.obspy_to_patch`, dascore's conversion handing back dasrust's patch (Derrick, 2026-11-26).

**xarray** (Derrick, 2026-11-26), dasrust's own and matching dascore's at the boundary:
- `Patch.io.to_xarray` and `xarray.patch_to_xarray`, `xarray.xarray_to_patch` (also as `io.xarray_to_patch`), dasrust's patches in and out;
- `Spool.io.to_xarray` and `xarray.spool_to_xarray`: the DataTree of the outputs dasrust's `chunk` merges, a dask block per member;
- `xarray.index`: dascore's `CoordIndex` and `CoordTransform`, serving dasrust's coordinates;
- the `.dc` accessor, through dasrust's patches.

## Out of scope

Derrick, 2026-11-26; each is logged in `docs/deviations.md`:
- `merge_coord_managers`, dascore's helper, which merges into dascore's managers;
- `Patch.equals` across libraries: a dasrust patch never equals a dascore one;
- float16 and float128 coordinates beyond their values, indexing and ids;
- `patch_function` stamping the members of a dasrust spool it returns: dascore keeps another package's spool as it is;
- `PatchCatalog`, dascore's, which builds dascore's patches.

`get_coord` takes `datetime.datetime` and `timedelta` ends as numpy's nanosecond scalars (a datetime64 grid, logged).

**Inventory:** `Inventory` and `get_example_inventory` are dascore's, forwarded.

**Interfaces** (`dascore.core.interfaces`): dasrust's coordinates, manager and lazy array register with `BaseNumericCoord`, `BaseStringCoord`, `BaseCoordManager` and `BaseLazyArray`, and its `Spool` subclasses `BaseSpool`, so they pass every check dascore makes with an interface. A check against one of dascore's concrete classes (`NumericCoord`, `CoordString`, `CoordManager`, `LazyArray`, `Spool`) asks for dascore's own and fails on dasrust's objects (Derrick, 2026-11-26).

## Deferred

- **Annotations:** `AnnotationSet`.
- **Plan builders:** dascore's `build_chunk_plan` and its kin, which plan over a frame rather than a spool.
- **Other:** `PatchProcessor` and processors, `Pipeline` (dascore's, forwarded: it runs dasrust's patches and predicts their metadata as dascore's), and `scan_payloads`.
- **Spool input types:** `dc.spool.register`, `dispatch` and `registry` (the hook for spools from new input types).
- **Pickle files:** dascore's PICKLE file format for dasrust objects. dasrust's patches and spools pickle (`copy`, multiprocessing, `map`), but dascore's format does not detect their pickles (Derrick, 2026-11-25).
- **Remote paths:** remote indexing was already dropped. Reads of a remote single file come through dascore.
- **Processing outside the gate subset:** whatever fails is listed and comes later.
