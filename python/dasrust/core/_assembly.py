"""Assemble member patches using their coordinates, attributes and backends."""

import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
from dascore.exceptions import CoordError, CoordMergeError, UnitError
from dascore.extensions import LazyArray, operation_id, stamp
from dascore.units import get_quantity
from dascore.warnings import DASCoreWarning
from pint import DimensionalityError

from dasrust import _engine
from dasrust._borrowed import (
    _is_missing,
    _joinable,
    _lowest_units,
    _match_merge_units,
    _refuse_mixed,
    combine_patch_attrs,
    join,
    merge_layout,
)
from dasrust._helpers import maybe_add_history_str


def _aligned(patches, dim):
    target, aligned = None, []
    dims = patches[0].dims
    for patch in patches:
        patch, target = _match_merge_units(patch, dim, target)
        if not patch.dims == dims:
            patch = patch.transpose(*dims)
        aligned.append(patch)
    return aligned, dims


def _descending(managers, dim):
    """Have the first of an output's members state that its labels run down.

    A merge joins from the top where a member runs down, which members of one
    sample, stating no step, do not tell where their output's grid does.
    """
    coords = [x.coord_map[dim] for x in managers]
    if any(x.reverse_sorted for x in coords):
        return managers
    step = -np.timedelta64(1, "ns") if coords[0].dtype.kind in "mM" else -1
    first = managers[0].update(**{dim: coords[0].update(step=step)})
    return [first, *managers[1:]]


def _order(managers, dim):
    minima, reverse = [], False
    for coords in managers:
        coord = coords.coord_map[dim]
        reverse |= bool(coord.reverse_sorted)
        minima.append(coord.min())
    return sorted(range(len(managers)), key=minima.__getitem__, reverse=reverse)


def _offsets(patches, order, axis):
    offsets, offset = [0] * len(patches), 0
    for index in order:
        offsets[index] = offset
        offset += patches[index].shape[axis]
    return offsets


def prepare_merge(dim, patches, streamed, descends):
    """Yield the data join, then prepared members before other warnings."""
    aligned, dims = _aligned(patches, dim)
    axis = dims.index(dim)
    _refuse_mixed([p._data for p in aligned], "Merging patches")
    coords = [p.coords for p in aligned]
    if descends:
        coords = _descending(coords, dim)
    order = _order(coords, dim)
    data = yield _engine.assembly_join, ([aligned[k] for k in order], axis, streamed)
    attrs = [p.attrs for p in aligned]
    yield SimpleNamespace(
        first=patches[0],
        aligned=aligned,
        dims=dims,
        axis=axis,
        order=order,
        data=data,
        coords=coords,
        attrs=attrs,
    )


def finish_merge(dim, prepared, coords, attr_options, coord_options, stamped):
    """Complete attributes and construction after the native warning boundaries."""
    attr_options["drop_attrs"] = stamped
    attr_options["merge_params"] = merge_layout(
        dim,
        _offsets(prepared.aligned, prepared.order, prepared.axis),
        coord_options.get("conflict"),
    )
    attrs = combine_patch_attrs(prepared.attrs, **attr_options)
    coords = _engine.get_coord_manager(coords)
    return _engine.assembly_patch(
        prepared.first, prepared.data, coords, attrs, list(prepared.dims)
    )


def merged_coord(dim, coords, options):
    """Forward quiet coordinate recovery to the native manager boundary."""
    return _engine.assembly_coords(dim, coords, options)


def _has_coord(patch, name):
    try:
        return name in patch.coords.coord_map
    except BaseException:
        return False


def _different_dims(holders, name, dims):
    different = False
    for patch in holders:
        if not patch.coords.dim_map[name] == dims:
            different = True
    return different


def _different_values(holders, name):
    reference = holders[0].coords.coord_map[name]
    different = False
    for patch in holders:
        if patch.coords.coord_map[name] != reference:
            different = True
    return different


def _coordinate_state(patches, name, dim):
    holders = [p for p in patches if _has_coord(p, name)]
    dims = holders[0].coords.dim_map[name]
    bad = _different_dims(holders, name, dims)
    if not bad and dim in dims:
        bad = len(holders) != len(patches)
    elif not bad:
        bad = _different_values(holders, name)
    return holders, dims, bad


def _adopt_coord(patches, name, dim, holders, dims):
    first_holds = name in patches[0].coords.coord_map
    if dim not in dims and len(holders) != len(patches) and not first_holds:
        coords = patches[0].coords.update(
            **{name: (dims, holders[0].coords.coord_map[name])}
        )
        patches[0] = patches[0].update(coords=coords)


def _reconciled(patches, dim):
    patches = [p.drop_private_coords() for p in patches]
    first_dims = patches[0].dims
    names = sorted({name for p in patches for name in p.coords.coord_map} - {dim})
    unreconciled = []
    for name in names:
        holders, dims, bad = _coordinate_state(patches, name, dim)
        if bad:
            unreconciled.append(name)
            continue
        _adopt_coord(patches, name, dim, holders, dims)
    if unreconciled:
        raise CoordMergeError(
            f"Cannot concatenate along {dim!r}: the coordinates {unreconciled!r} "
            "cannot be reconciled — the patches hold different values, attach "
            "them to different dimensions, or some patch does not state them. "
            "Drop them before concatenating."
        )
    return patches, first_dims


def _data_units(patches, attrs):
    stated = (p.attrs.data_units for p in patches)
    units = next((unit for unit in stated if not _is_missing(unit)), None)
    if units is not None:
        same = str(get_quantity(units))
        for index, patch in enumerate(patches):
            if str(get_quantity(patch.attrs.data_units)) != same:
                patches[index] = patch.convert_units(units)
        attrs = attrs.update(data_units=units)
    return attrs


def _new_axis(patches, dim, dims):
    _refuse_mixed([p._data for p in patches], "Joining patches")
    arrays = [p.data for p in patches]
    dims = (*dims, dim)
    axis = len(dims) - 1
    if any(isinstance(array, LazyArray) for array in arrays):
        data = yield join, (arrays, axis, True)
    else:
        data = yield np.stack, (arrays, axis)
    coords = patches[0].coords.update(**{dim: (dim, len(patches))})
    return data, coords, dims


def _dimension_members(patches, dim):
    members = [p.get_coord(dim) for p in patches]
    units = _lowest_units(members)
    if units is None:
        stated = (m.units for m in members)
        units = next((unit for unit in stated if unit is not None), None)
    if units is not None:
        members = [m if m.units is None else m.convert_units(units) for m in members]
    return members, units


def _in_order(members, joined):
    minima = [seg.min() for m in members if not m.degenerate for seg in m.segments]
    return minima == sorted(minima, reverse=joined.reverse_sorted)


def _joined_coord(members, dim, units):
    try:
        joined = _engine.concat_coords(*members)
    except (CoordError, TypeError):
        joined = None
    if joined is not None and _in_order(members, joined):
        return joined
    values = np.concatenate(_joinable(members, dim), 0)
    joined = _engine.get_coord(data=values, units=units, snap=True)
    ordered = joined.sorted or joined.reverse_sorted
    partial = joined._partial
    null = pd.isnull(values).any()
    if not (ordered or partial or null):
        warnings.warn(
            f"Concatenating along {dim!r} gave labels out of order, as the "
            "patches overlap or are not in order.",
            DASCoreWarning,
            stacklevel=5,
        )
    return joined


def _rider(patches, name, dims, dim):
    members = [p.get_coord(name) for p in patches]
    unjoinable = None
    try:
        units = _lowest_units(members)
        if units is not None:
            members = [m.convert_units(units) for m in members]
    except (DimensionalityError, UnitError) as error:
        unjoinable = CoordMergeError(
            f"Cannot concatenate along {dim!r}: the coordinate {name!r} is stated "
            f"in units which do not convert to one another ({error}). "
            "Pass conflict='drop' to leave it out."
        )
    if unjoinable is not None:
        raise unjoinable
    axis = dims.index(dim)
    arrays = _joinable(members, dim)
    coord = _engine.get_coord(data=np.concatenate(arrays, axis), units=units)
    return dims, coord


def _riders(patches, dim):
    out = {}
    for name, dims in patches[0].coords.dim_map.items():
        if name != dim and dim in dims:
            out[name] = _rider(patches, name, dims, dim)
    return out


def _existing_axis(patches, dim, dims):
    members, units = _dimension_members(patches, dim)
    update = {dim: _joined_coord(members, dim, units)}
    update.update(_riders(patches, dim))
    coords = patches[0].coords.update(**update)
    axis = dims.index(dim)
    _refuse_mixed([p._data for p in patches], "Joining patches")
    data = yield _engine.assembly_join, (patches, axis, False)
    return data, coords, dims


def prepare_concatenated(patches, dim, count, conflict):
    """Yield the data join, then prepared members before their history warning."""
    patches, dims = _reconciled(patches, dim)
    attrs = combine_patch_attrs([p.attrs for p in patches], conflict=conflict)
    attrs = _data_units(patches, attrs)
    operation = operation_id(
        "Concatenate", {"arguments": ((dim, count),), "conflict": conflict}
    )
    first = patches[0]
    if dim not in dims:
        data, coords, dims = yield from _new_axis(patches, dim, dims)
    else:
        data, coords, dims = yield from _existing_axis(patches, dim, dims)
    members = [p.attrs for p in patches]
    yield SimpleNamespace(
        first=first,
        data=data,
        coords=coords,
        dims=dims,
        attrs=attrs,
        members=members,
        operation=operation,
    )


def finish_concatenated(prepared):
    """Stamp and construct the concatenation after its native history warning."""
    attrs = maybe_add_history_str(prepared.attrs, "concatenate")
    attrs = stamp(attrs, prepared.members, prepared.operation)
    return _engine.assembly_patch(
        prepared.first, prepared.data, prepared.coords, attrs, prepared.dims
    )
