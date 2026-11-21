"""
The edge between Python values and the engine's coordinate manager.

Coordinate inputs become coordinates the engine reads, queries become the
coordinates and positional keys they select, and engine managers become
public ones.
"""

from collections.abc import Mapping

import dascore
import numpy as np
from dascore.utils.indexing import compose_indexers, positional_indexer
from dascore.utils.misc import _apply_union_indexers, _matches_prefix_suffix, iterate

from daso3 import _engine
from daso3.core import _edge, _view

LIMITS = ("step", "min", "max")


def wrap(engine, cm=None):
    """The public manager of an engine one; cm itself where it is unchanged."""
    if cm is not None and engine is cm._e:
        return cm
    from daso3.core.coordmanager import CoordManager  # noqa: PLC0415 (it imports this)

    out = object.__new__(CoordManager)
    out._e = engine
    return out


def held(value):
    """A coordinate as the engine reads it: daso3's as it is, dascore's converted."""
    from daso3.core.coords import CoordString, NumericCoord  # noqa: PLC0415

    if isinstance(value, NumericCoord | CoordString):
        return value
    return _edge.coordinate(value)


def coordinate(value):
    """What `_get_coord` reads a value as: a coordinate, a mapping or data."""
    out = held(value)
    if out is not None:
        return out
    from daso3.core.coords import get_coord  # noqa: PLC0415 (coords imports this)

    if hasattr(value, "model_dump"):
        value = value.model_dump(exclude_defaults=True)
    if isinstance(value, Mapping):
        return get_coord(**value)
    return get_coord(data=value)


def item(name, value):
    """One coordinate input: `(name, form, dims, coordinate, shape)`."""
    if not isinstance(value, tuple):
        return name, "simple", None, coordinate(value), None
    if len(value) != 2:
        return name, "unpaired", None, None, None
    dims, given = value
    shape = (given,) if isinstance(given, int) else np.shape(given)
    named = [x for x in iterate(dims) if x]
    return name, "nested", named, coordinate(given), tuple(shape)


def limit(cm, key, value, kwargs):
    """A `{dim}_{attr}` key: `coord.update(attr=value)` as the engine reads it."""
    from daso3.core.coords import NumericCoord  # noqa: PLC0415 (coords imports this)

    target, attr = key.rsplit("_", 1)
    coord, given = cm.coord_map.get(target), {attr: value}
    beside = kwargs.get(target)
    if isinstance(beside, tuple) and len(beside) == 2:
        # the coordinate given in the same call is the one the limit moves
        coord = _edge.public(held(beside[1])) or coord
    if not isinstance(coord, NumericCoord):
        return target, attr, {}, {} if value is None else _edge.request(given)
    changed = _edge.limits(coord, _edge.changed(coord, given))
    return target, attr, _edge.request(given, coord), changed


def updated(cm, kwargs, grid=()):
    """`update` (or `_update_grid` of `grid`) of a manager."""
    keys = [k for k in set(kwargs) if _matches_prefix_suffix(k, LIMITS, cm.dims)]
    limits = [limit(cm, k, kwargs[k], kwargs) for k in keys]
    rest = {k: v for k, v in kwargs.items() if k not in keys}
    adds = [item(k, v) for k, v in rest.items() if v is not None]
    drops = [k for k, v in rest.items() if v is None]
    runs = _edge.max_index_runs()
    return wrap(cm._e.update(adds, drops, limits, list(grid), runs), cm)


def built(coords, dims, shape):
    """`get_coord_manager` of a mapping (or nothing)."""
    names = isinstance(coords, Mapping) and all(isinstance(x, str) for x in coords)
    if dims is None and not names:
        dims = ()
    coords = {} if coords is None else coords
    inputs = [item(k, v) for k, v in coords.items()]
    fill = list(set(dims) - set(coords)) if dims and shape else []
    listed = None if dims is None else list(dims)
    sized = None if shape is None else list(shape)
    out = _engine.get_coord_manager(inputs, listed, sized, fill, _edge.max_index_runs())
    return wrap(out)


def manager_of(value):
    """A daso3 manager as it is, a dascore one converted; else None."""
    from daso3.core.coordmanager import CoordManager  # noqa: PLC0415 (it imports this)

    if isinstance(value, CoordManager):
        return value
    if not isinstance(value, dascore.core.coordmanager.CoordManager):
        return None
    if (engine := _view.origin(value)) is not None:
        return wrap(engine)
    entries = [(n, value.dim_map[n], held(c)) for n, c in value.coord_map.items()]
    return wrap(_engine.manager_new(list(value.dims), entries, value.scalar))


def rebuild(dims, scalar, entries):
    """A manager from its parts, exactly as it was."""
    return wrap(_engine.manager_new(list(dims), entries, scalar))


def picks(cm, queries, group, operation, relative, samples):
    """The coordinates a group's queries select, and each dimension's indexer."""
    picked = {}
    for name in group:
        coord = cm._e.queried(name)
        picked[name] = getattr(coord, operation)(
            queries[name], relative=relative, samples=samples
        )
    reduced = {cm.dim_map[n][0]: x for n, (_, x) in picked.items() if cm.dim_map[n]}
    return {n: c for n, (c, _) in picked.items()}, reduced


def resolved(cm, queries, group, how):
    """A group's selected coordinates and the positional key of each dimension."""
    operation, relative, samples = how[:3]
    if operation == "isel":
        chosen, raw = {}, {dim: queries[dim] for dim in group}
    else:
        chosen, raw = picks(cm, queries, group, operation, relative, samples)
    keys = {d: positional_indexer(v, len(cm.coord_map[d])) for d, v in raw.items()}
    return chosen, keys


def composed(indexers, sizes, keys):
    """Compose a group's keys onto those so far, on the original grid."""
    for dim, key in keys.items():
        previous = indexers.get(dim, slice(None))
        indexers[dim] = compose_indexers(sizes[dim], previous, key)


def selected(cm, queries, array, how):
    """
    `_select`: each group of queries applied in turn. `how` is the
    operation, its flags (relative, samples, drop) and the indexers to
    compose on the original grid, or None.
    """
    operation, relative, samples, drop, indexers = how
    if relative or samples:
        cm._e.check_relative(dict(queries))
    groups = [list(queries)] if operation == "isel" else cm._e.groups(list(queries))
    sizes = dict(zip(cm.dims, cm.shape))
    for group in filter(None, groups):
        chosen, keys = resolved(cm, queries, group, how)
        if indexers is not None:
            composed(indexers, sizes, keys)
        key = tuple(keys.get(dim, slice(None)) for dim in cm.dims)
        cm = wrap(cm._e.apply(chosen, keys, drop, _edge.max_index_runs()), cm)
        array = _apply_union_indexers(key, array)
    return cm, array


def typed_step(step, start):
    """A missing step as a typed null, as `PatchAttrs.flat_dump` writes one."""
    if step is not None:
        return step
    if isinstance(start, np.datetime64 | np.timedelta64):
        return np.timedelta64("NaT", "ns")
    if isinstance(start, float | np.floating):
        return np.nan
    return None


def axis_key(ndim, axis, indexer):
    """A data indexer: the coordinate's on one axis, everything on the rest."""
    out = [slice(None, None)] * ndim
    out[axis] = indexer
    return tuple(out)
