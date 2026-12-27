"""Prepare patch members with the instructions already resolved by their plan."""

import numpy as np
from dascore.exceptions import MissingPatchError
from dascore.extensions import operation_context
from dascore.units import get_quantity

from dasrust import _borrowed, _engine
from dasrust._borrowed import (
    _is_missing,
    _regridded,
    _split_coord_merge_kwargs,
    on_stretch_grid,
)
from dasrust._helpers import fully_open, suppress_warnings
from dasrust.core._assembly import concatenated_coords, merged_coord
from dasrust.core.patch import Patch


def data_units(patches):
    """Put members in the first stated data units, preserving their order."""
    for patch in patches:
        units = patch.attrs.data_units
        if not _is_missing(units):
            target = get_quantity(units)
            shown = str(target)
            return [
                p
                if str(get_quantity(p.attrs.data_units)) == shown
                else p.convert_units(target)
                for p in patches
            ]
    return patches


def alone(coords, name):
    """Project a manager onto one coordinate, or report its absence."""
    if name is None:
        return coords
    coord = coords.coord_map.get(name)
    if coord is None:
        return None
    return _engine.get_coord_manager({name: coord}, (name,))


def _new_patch(**kwargs):
    """Construct an operation's patch after its arguments have been evaluated."""
    with operation_context():
        return Patch(**kwargs)


def recovered(coords):
    """Make a sample-free patch for coordinate recovery during planning."""
    data = np.broadcast_to(np.float64(0), coords.shape)
    return _new_patch(data=data, dims=coords.dims, coords=coords)


def on_grid(patch, dim, row):
    """Apply stretch labels and their identity while keeping the data unread."""
    coords = patch.coords
    grid, attrs = _regridded(coords, patch.attrs, dim, row)
    if grid is coords:
        return patch
    out = _new_patch(data=patch._data, coords=grid, attrs=attrs, dims=patch.dims)
    out._backend = patch._backend
    return out


def joined_managers(managers, dim, options, down):
    """Join recovered coordinates, concatenated without options, without a warning."""
    if len(managers) == 1:
        return managers[0]
    if options is None:
        with suppress_warnings(UserWarning):
            return concatenated_coords(managers, dim)
    _, options = _split_coord_merge_kwargs(options)
    options["warn"] = False
    return _engine.get_coord_manager(merged_coord(dim, managers, options, down))


def finished_coords(coords, dim, row, grid, name):
    """Place recovered coordinates and drop riders lacking filled labels.

    None where they do not hold the one asked for by name, and with the steps
    their labels infer where they do, as dascore reads one alone.
    """
    coords = on_stretch_grid(coords, dim, row)
    current = coords.coord_map.get(dim)
    if grid is not None and current is not None and len(grid) != len(current):
        riding = [
            name for name, dims in coords.dim_map.items() if name != dim and dim in dims
        ]
        coords = coords.drop_coords(*riding)[0]
        coords = coords._update_grid(dim, **{dim: grid})
    if name is None:
        return coords
    if name not in coords.coord_map:
        return None
    held = {x: (coords.dim_map[x], coord) for x, coord in coords.coord_map.items()}
    return _engine.get_coord_manager(held, coords.dims)


def snapped(snap, coords):
    """Snap held dimension labels, leaving warnings for the patch load."""
    names, kwargs = snap
    dims = coords.dims
    names = [name for name in (names or dims) if name in dims]
    with suppress_warnings(UserWarning):
        out = coords.snap(*names, **kwargs)
    return out[0]


def bounded(selectors):
    """Names whose selectors bound an unresolved coordinate."""
    return [
        name
        for name, value in selectors.items()
        if value is not None and value is not ... and not fully_open(value)
    ]


def _labelled(patch, dim):
    """Whether the member holds any labels on the planned coordinate."""
    coord = patch.coords.coord_map.get(dim)
    return coord is not None and len(coord) > 0


def _trim_other(patch, trims, windows):
    """Apply explicit trim dimensions only where their bounds cut labels."""
    for dim, ends in trims.items():
        if dim not in windows:
            continue
        coord = patch.get_coord(dim)
        lo, hi = ends
        if len(coord) == 0 or (lo <= coord.min() and hi >= coord.max()):
            continue
        patch = patch.select(**{dim: tuple(ends)})
    return patch


def _coord_units(patch, dim):
    """Read coordinate units, preserving the loader's missing-item fallback."""
    coords = patch.coords.coord_map
    try:
        coord = coords[dim]
    except BaseException:
        return None
    return coord.units


def _convert_coord(patch, dim, units):
    """Convert a stated coordinate unit using the undecorated operation."""
    if units is None:
        return patch
    current, wanted = _coord_units(patch, dim), get_quantity(units)
    # one quantity stands for each spelling, and pint compares slowly
    if current is None or current is wanted or get_quantity(current) == wanted:
        return patch
    return _borrowed.convert_units_raw_function(patch, **{dim: units})


def _cut_window(patch, dim, window, units, numeric, file):
    """Trim the planned window, distinguishing an empty file read from a selection."""
    lo, hi = window
    # a coordinate stating units is in the plan's by now, and so are numbers
    if units and numeric and _coord_units(patch, dim) is None:
        quantity = get_quantity(units)
        lo, hi = lo * quantity, hi * quantity
    axis = patch.get_axis(dim) if dim in patch.dims else None
    before = 1 if axis is None else patch.shape[axis]
    patch = patch.select(**{dim: (lo, hi)})
    if before > 0 and (1 if axis is None else patch.shape[axis]) == 0 and file:
        raise MissingPatchError(
            "No patch remained after applying load filters; the requested range "
            "may have trimmed it to nothing."
        )
    return patch


def trimmed(patch, dim, trims, windows, local, units, window, numeric, file):
    """Apply a loaded member's trims and units in the assembler's order."""
    patch = _trim_other(patch, trims, windows)
    if local and _labelled(patch, dim) and dim in trims and dim in patch.dims:
        patch = patch.select(**{dim: tuple(trims[dim])})
    patch = _convert_coord(patch, dim, units)
    if window is not None and _labelled(patch, dim):
        patch = _cut_window(patch, dim, window, units, numeric, file)
    return patch
