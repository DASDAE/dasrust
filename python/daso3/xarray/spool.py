"""
A spool as a lazy, dask-backed xarray DataTree, as dascore converts one.

The segments are the outputs daso3's `chunk` merges along the dimension, each
read through its lazy array (no backend, as dascore reads its own source): a
block per member, a member read from a stored array cut where the block size asks.
"""

import uuid

import numpy as np
import pandas as pd
from dascore.config import get_config
from dascore.exceptions import PatchConversionError
from dascore.utils.chunk_plan import _resolve_group_attrs
from dascore.utils.misc import optional_import
from dascore.utils.time import to_float
from dascore.xarray import spool as blocks

from daso3.xarray.patch import to_dataarray


def _block_size(block_size) -> int:
    """The block ceiling in bytes: the config's by default, zero for none."""
    if block_size is None:
        block_size = get_config().xarray_block_size
    if isinstance(block_size, str):
        block_size = optional_import("dask.utils").parse_bytes(block_size)
    if block_size < 0:
        msg = (
            f"block_size must be a size in bytes or zero, not {block_size}. "
            "Zero reads each source patch as one block."
        )
        raise PatchConversionError(msg)
    return block_size


def _stepless(contents, dims) -> set:
    """The dimensions some row spans with no step stated."""
    out = set()
    for d in dims:
        if f"{d}_step" in contents:
            spans = contents[f"{d}_min"] != contents[f"{d}_max"]
            out |= {d} if (contents[f"{d}_step"].isna() & spans).any() else set()
    return out


def _refuse_stepless(patch, stepless, low, high):
    """Refuse an output of labels no row states a step for: none can size it."""
    for name in stepless & set(patch.dims):
        coord = patch.get_coord(name)
        if coord.step is None and getattr(coord, "runs_count", 1) == 1:
            msg = (
                f"Cannot size a lazy array: a patch spanning {low} to "
                f"{high} records no sampling step for one of its "
                "dimensions, or no dtype, in the spool index; an index made "
                "before dtypes were recorded needs spool.update()."
            )
            raise PatchConversionError(msg)


def _dims(contents) -> set:
    """The dimensions the rows name."""
    return {d for text in contents["dims"].dropna() for d in str(text).split(",")}


def _refuse_pending(spool, contents, dim):
    """Refuse selections the arrays cannot be sized after, and descending dims."""
    dims = _dims(contents)
    for selected, samples, relative in spool._state.residuals:
        if not selected or (samples and set(selected) <= dims):
            continue
        kind = "relative selections" if relative else "value selections"
        if samples:
            kind = "sample selections on associated coordinates"
        msg = (
            f"Cannot convert a spool with pending {kind} (on {sorted(selected)}): "
            "such bounds are candidacy, not sample positions, so the lazy arrays "
            "cannot be sized. Convert first and select on the tree, or select "
            "dimensions with samples=True."
        )
        raise PatchConversionError(msg)
    steps = contents.get(f"{dim}_step")
    if steps is not None and (to_float(steps.values) < 0).any():
        msg = (
            f"A descending '{dim}' coordinate is not supported by to_xarray; "
            f"sort the patches along {dim} first."
        )
        raise PatchConversionError(msg)


def _pieces(spans, count, limit):
    """Samples per block along the dimension: per member, a stored one cut."""
    out, at = [], 0
    for start, stop, stored in spans:
        if start > at:
            out.append(start - at)
        pieces = blocks._block_pieces(stop - max(start, at), limit if stored else None)
        out.extend(high - low for low, high in pieces)
        at = max(at, stop)
    return [*out, count - at] if at < count else out


def _stated_attrs(patch, selected: bool) -> dict:
    """
    A segment's attrs as a store holds them: no history, and no data id
    where a selection left the members' ids unknown without loading.
    """
    attrs = blocks._store_attrs(patch.attrs)
    if selected:
        attrs.pop("data_id", None)
    return attrs


class _Made:
    """
    A lazy array as dask reads it, each block made where it is read: dask
    leaves an array-like block as it is, so it would hold lazy pieces and
    make them all only where it joins them.
    """

    def __init__(self, data):
        self.data, self.shape, self.dtype = data, data.shape, data.dtype
        self.ndim = data.ndim

    def __getitem__(self, key):
        return np.asarray(self.data[key])


def _segment(patch, dim, block_size, name, selected):
    """One output's dask-backed DataArray."""
    da = optional_import("dask.array")
    data, axis = patch._data, patch.dims.index(dim)
    spans = getattr(data, "member_spans", lambda axis: [])(axis)
    sizes = dict(zip(patch.dims, data.shape, strict=True))
    limit = blocks._samples_per_block(block_size, data.dtype, sizes, dim)
    along = _pieces(spans, data.shape[axis], limit)
    chunks = tuple(tuple(along) if d == dim else (sizes[d],) for d in patch.dims)
    meta = np.empty((0,) * data.ndim, dtype=data.dtype)
    array = da.from_array(_Made(data), chunks=chunks, meta=meta, name=name)
    riders = [x for x in patch.coords.coord_map if x not in patch.dims]
    coords = patch.coords.drop_coords(*riders)[0]
    attrs = _stated_attrs(patch, selected)
    return to_dataarray(array, coords, attrs, (dim,), False)


def spool_to_xarray(
    spool,
    dim="time",
    group=None,
    tolerance=None,
    conflict="raise",
    block_size=None,
    max_shift=None,
):
    """
    Convert a spool to a lazy, dask-backed xarray DataTree.

    See <https://dascore.org/api/dascore/xarray/spool/spool_to_xarray.html>.
    """
    xr = optional_import("xarray")
    block_size = _block_size(block_size)
    contents = spool.get_contents()
    if not len(contents):
        return xr.DataTree()
    _refuse_pending(spool, contents, dim)
    attrs = list(_resolve_group_attrs(group, contents.columns))
    # the arguments given, so each output's id is the one chunk gives
    given = dict(tolerance=tolerance, group=group, max_shift=max_shift)
    kwargs = {k: v for k, v in given.items() if v is not None}
    if conflict != "raise":
        kwargs["conflict"] = conflict
    chunked = spool.set_backend(None).chunk(**{dim: None}, **kwargs)
    outputs = chunked.get_contents().reset_index(drop=True)
    names, codes = blocks._xarray_group_nodes(outputs, attrs)
    token, tree = uuid.uuid4().hex, {}
    selected = any(x[0] for x in spool._state.residuals)
    stepless = _stepless(contents, _dims(contents))
    for code, sub in outputs.groupby(codes.to_numpy(), sort=True):
        node, first = f"/{names[code]}", sub.iloc[0]
        stated = {key: first[key] for key in attrs if pd.notnull(first[key])}
        tree[node] = xr.Dataset(attrs=stated)
        for num, row in enumerate(sub.sort_values(f"{dim}_min").index):
            name = f"daso3-segment-{token}-{row}"
            patch, ends = chunked[row], outputs.loc[row, [f"{dim}_min", f"{dim}_max"]]
            _refuse_stepless(patch, stepless, *ends)
            array = _segment(patch, dim, block_size, name, selected)
            tree[f"{node}/segment_{num}"] = xr.Dataset({"data": array})
    return xr.DataTree.from_dict(tree)
