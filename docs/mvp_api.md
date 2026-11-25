# MVP API (draft for Derrick to cut)

This is the slice of dascore dev's public API that daso3 implements, with each part matching dascore at the boundary. Everything else in `daso3`'s namespace comes from dascore unchanged. A test reads this list and asserts that each name under "Implemented by daso3" exists on the daso3 class and is not inherited from dascore; the run methods belong to dascore's dataclasses and are checked through the dascore view.

## Implemented by daso3

**Top level**
- `spool`, `read`, `scan`, `scan_to_df`, `get_format`
- `Patch`, `Spool`, `BaseSpool`, `PatchAttrs`, `PatchSummary`
- `CoordManager`, `get_coord`, `get_coord_manager`
- `get_example_patch`, `get_example_spool`: these return daso3 objects.

**Coordinates: all of them**
- Types, as at the pinned commit: `NumericCoord` (built from `Grid`, `Labels` and `Blank` runs), `CoordString`, `CoordSummary`, plus `get_coord` and `concat_coords`.
- Coordinate methods: `select`, `snap`, `sort`, `order`, `update`, `update_limits`, `change_length`, `align_to`, `reduce_coord`, `convert_units`, `set_units`, `simplify_units`, `get_sample_count`, `get_next_index`, `get_discontinuities`, `index`, `coord_range`, `min`, `max`, `empty`, `new`, `approx_equal`, `from_labels`, `to_summary`.
- Coordinate properties: `values`, `data`, `data_id`, `units`, `unit_str`, `step`, `step_exact`, `size`, `ndim`, `segments`, `runs_count`, `evenly_sampled`, `sorted`, `reverse_sorted`, `degenerate`.
- Run methods, on the `Grid` and `Labels` runs a coordinate's `runs` gives (dascore's dataclasses, built by the dascore view, coordinates.md §5): `Grid.resized`, `Grid.sliced`, `Grid.index_of`, `Grid.canonical`, `Grid.labels`, `Grid.end_ticks`, `Grid.ideal_origin`, `Grid.exact`, `Labels.window`.
- `CoordManager`: `isel`, `select_indexers`, `coord_map`, `dim_map`, `dim_to_coord_map` and `coord_shapes`, which the processing gate needs. Then every public method: `select`, `order`, `update`, `update_coords`, `new`, `drop_coords`, `drop_private_coords`, `drop_disassociated_coords`, `disassociate_coord`, `rename_coord`, `set_dims`, `set_units`, `convert_units`, `simplify_units`, `transpose`, `squeeze`, `flip`, `sort`, `snap`, `decimate`, `get_coord`, `get_array`, `get_axis`, `get_coord_tuple_map`, `coord_range`, `coord_size`, `min`, `max`, `step`, `keys`, `equals`, `make_broadcastable_to`, `validate_data`, `to_summary_dict`.

**Patch core**
- Construction: from data, coords, dims and attrs.
- Properties: `data`, `coords`, `dims`, `attrs`, `shape`, `ndim`, `size`, `dtype`.
- Methods: `new`, `update`, `update_attrs`, `update_coords`, `select`, `unselect`, `transpose`, `squeeze`, `append_dims`, `rename_coords`, `set_dims`, `set_units`, `convert_units`, `simplify_units`, `drop_coords`, `drop_private_coords`, `sort_coords`, `snap_coords`, `flip`, `order`, `get_coord`, `get_array`, `get_axis`, `coords_from_df`, `make_broadcastable_to`, `equals`, `get_patch_name`, `__repr__`.

**Processing from dascore: the gate subset.** These run from dascore's own code on daso3 patches, and their boundary tests must pass. Their compute dispatches through dascore's kernel registry to daso3's array backend: bridge kernels first, then Rust kernels where measured faster (`docs/design/processing-compat.md` §5).
- `pass_filter`, `decimate`, `resample`, `interpolate`, `detrend`, `demean`, `taper`, `normalize`, `standardize`;
- `dft`, `idft`, `hilbert`, `envelope`, `differentiate`, `integrate`;
- `mean`, `sum`, `max`, `min`, `std`, `rolling`, `roll`, `pad`, `fillna`, `dropna`, `where`.

The other processing methods are attached too and measured. Failures are listed, not blocked on.

**Lazy arrays**
- Patch data can be a lazy array: numpy-like `shape`, `dtype`, slicing and `__array__`.
- Spools and reads produce lazy patches that fill through the engine.

**Spool**
- Construction: `spool(path | list of paths | patch | list of patches | spool)`.
- Methods: `select`, `unselect`, `chunk`, `update`, `sort`, `get_contents`, `get_gaps`, `get_coverage`, `concatenate`, `get_patch_names`, `map`, `split`, `iterate`, `load`, `load_coords`, and the property `unresolved_coords`.
- Protocol: `len`, iteration, indexing by int or slice, and `+` (union).

**IO**
- `read`, `scan`, `scan_to_df` and `get_format` for every format, natively where a kernel exists and through dascore's FiberIO otherwise.
- `write` through dascore's writers.

## Deferred

- **Inventory:** `Inventory`, `get_example_inventory`, and the spool verbs `attach_inventory`, `conform_to_inventory`, `remove_inventory`, `enrich`, `expand_by` and `cut`.
- **Annotations:** `AnnotationSet`.
- **Spool verbs:** `stack` and `chunk_plan` (the public plan object and its builders).
- **Other:** `PatchProcessor` and processors, and `scan_payloads`.
- **Remote paths:** remote indexing was already dropped. Reads of a remote single file come through dascore.
- **Processing outside the gate subset:** whatever fails is listed and comes later.
