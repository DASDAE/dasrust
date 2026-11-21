"""dascore's recipes, sources and lazy arrays as the columns the engine reads."""

import numpy as np
import pandas as pd
from dascore.core.source import ArraySource
from dascore.exceptions import ParameterError
from dascore.lazy.array import LazyArray
from dascore.lazy.block import AXIS_FIELDS
from dascore.lazy.recipe import Recipe

_TEXT = ("format", "version", "key", "origin_id", "dtype", "offsets", "cast")
_NULLABLE = ("mtime_ns", "size_bytes")


def recipe(data) -> Recipe:
    """The dascore recipe a source, a lazy array or a recipe is."""
    if isinstance(data, ArraySource):
        return Recipe.from_source(data)
    if isinstance(data, LazyArray):
        if len(data.chain):
            msg = "daso3 holds lazy arrays with no operations pending."
            raise ParameterError(msg)
        return data.recipe
    if not isinstance(data, Recipe):
        msg = f"A LazyArray reads an array, a recipe or a source, not {data!r}."
        raise TypeError(msg)
    return data


def parts(data) -> tuple:
    """A recipe's shape, dtype, placement and members, one row per member."""
    found = recipe(data)
    frame = found.to_frame()
    rows = frame.iloc[:: found.ndim]
    axes = [frame[x].to_numpy(np.int64).tolist() for x in AXIS_FIELDS]
    columns = {x: rows[x].tolist() for x in _TEXT}
    columns["path"] = (rows["base_uri"] + rows["path"]).tolist()
    columns["chunk_rows"] = rows["chunk_rows"].astype(np.int64).tolist()
    for name in _NULLABLE:
        columns[name] = [None if pd.isna(x) else int(x) for x in rows[name]]
    columns["filled"] = rows["filled"].astype(bool).tolist()
    columns["value"] = rows["value"].tolist()
    # The dtype numpy allocates, which gives a zero-width text dtype a width.
    dtype = np.empty(0, found.dtype).dtype
    return found.shape, dtype, axes, columns
