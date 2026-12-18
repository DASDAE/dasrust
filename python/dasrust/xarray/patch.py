"""Conversions between dasrust's patches and xarray DataArrays, as dascore's."""

import importlib
import warnings
from pathlib import Path

import dascore
import numpy as np
from dascore.exceptions import PatchConversionError
from dascore.extensions import operation_context
from dascore.units import get_quantity_str

import dasrust
from dasrust import _borrowed
from dasrust._borrowed import optional_import
from dasrust._helpers import is_temporal
from dasrust.core.coords import get_coord
from dasrust.core.patch import Patch


def _lazy_index(name, coord, held: bool):
    """DASRust's lazy index of a coordinate, or None where it serves none."""
    index = importlib.import_module("dasrust.xarray.index")
    if held or index.is_servable(coord):
        return index.CoordIndex(index.CoordTransform(name, coord))
    return None


def patch_to_xarray(patch, lazy_coords=False):
    """
    Convert a patch to an xarray DataArray.

    See <https://dascore.org/api/dascore/xarray/patch/patch_to_xarray.html>.
    """
    named = not isinstance(lazy_coords, bool)
    if not named:
        lazy_coords = patch.dims if lazy_coords else ()
    return to_dataarray(patch.data, patch.coords, patch.attrs, lazy_coords, named)


def _store_attrs(attrs) -> dict:
    """Attrs as a DataArray states them: none unset, units as CF writes them."""
    out = {key: value for key, value in dict(attrs).items() if value is not None}
    if "data_units" in out:
        out["units"] = _borrowed._cf_unit_str(out["data_units"])
        out["data_units"] = get_quantity_str(out["data_units"])
    return out


def to_dataarray(data, manager, attrs, lazy_coords, held: bool):
    """A DataArray of data, a coordinate manager and attrs (patch_to_xarray)."""
    xr = optional_import("xarray")
    importlib.import_module("dasrust.xarray.accessor")
    full = {k: v for k, v in manager.coord_map.items() if not v._partial}
    served = {
        name: index
        for name in full
        if name in lazy_coords and manager.dim_map[name] == (name,)
        if (index := _lazy_index(name, full[name], held)) is not None
    }
    labels = {
        k: (manager.dim_map[k], v.values) for k, v in full.items() if k not in served
    }
    # xarray keeps a dasrust array as a duck array; it is numpy's memory
    data, attrs = dasrust._engine.as_numpy(data), _store_attrs(attrs)
    out = xr.DataArray(data, attrs=attrs, dims=manager.dims, coords=labels)
    for index in served.values():
        out = out.assign_coords(xr.Coordinates.from_xindex(index))
    for name, coord in full.items():
        if coord.units is not None and not is_temporal(coord.dtype):
            out.coords[name].attrs["units"] = _borrowed._cf_unit_str(coord.units)
    return out


def _refuse_stacked(data_array):
    """Refuse a stacked dimension, whose labels no patch dimension holds."""
    xr = optional_import("xarray")
    for index in data_array.xindexes.values():
        dim = getattr(index, "dim", None)
        stacked = isinstance(index, xr.indexes.PandasMultiIndex)
        if stacked and data_array.xindexes.get(dim) is index:
            msg = (
                f"Cannot convert the stacked dimension {dim!r} to a patch; "
                f"call .unstack({dim!r}) first, or .reset_index({dim!r}) to "
                "keep its levels as coordinates along it."
            )
            raise PatchConversionError(msg)


def _coord_from(data_array, name, coord):
    """A coordinate's dims and dasrust coordinate: one served lazily as it is."""
    units = None
    if not is_temporal(coord.dtype):
        units = _borrowed._cf_units(coord.attrs.get("units"), name)
    served = getattr(data_array.xindexes.get(name), "coordinate", None)
    if served is None:
        return coord.dims, get_coord(
            data=np.asarray(coord.values), units=units, snap=True
        )
    if not is_temporal(served.dtype):
        served = served.set_units(units)
    return coord.dims, served


def xarray_to_patch(data_array):
    """
    Convert an xarray DataArray to a dasrust patch.

    See <https://dascore.org/api/dascore/xarray/patch/xarray_to_patch.html>.
    """
    _refuse_stacked(data_array)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        coords = {
            k: _coord_from(data_array, k, v) for k, v in data_array.coords.items()
        }
        attrs = _borrowed._cf_attrs(data_array.attrs, data_array.name)
    # dascore points its units warnings at its caller; so does dasrust
    own = tuple(str(Path(x.__file__).parent) for x in (dascore, dasrust))
    for found in caught:
        warnings.warn(found.message, found.category, skip_file_prefixes=own)
    with operation_context():
        return Patch(
            coords=coords, attrs=attrs, dims=data_array.dims, data=data_array.data
        )
