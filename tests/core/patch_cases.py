"""
Seeded patch cases, and chains of patch-core operations on them.

A case is the data, coordinates, dims and attrs of one patch: the
coordinates of a manager case (dimensions of every coordinate family,
riders, cell edges, private and disassociated coordinates), sometimes a
dimension of two runs and a text rider, units, and data of a drawn dtype.
A chain runs 1-5 patch-core operations, their parameters drawn from
dascore's patch; each library then replays the chain on its own.
"""

import copy
import warnings

import dascore
import numpy as np
import pandas as pd

import dasrust
from core import coord_cases as mc
from core.coord_cases import _pick, build

ATTRS = [
    None,
    {},
    {"data_units": "m/s"},
    {"data_type": "velocity", "data_units": "m/s"},
    {"tag": "t1", "station": "S01", "network": "XX"},
    {"data_units": "strain", "instrument_id": "abc"},
    {"custom": 3, "tag": "c"},
]
DATA = ["f8", "f8", "f8", "f4", "i8", "c16", "nan"]
# The most samples a patch case or chain carries.
MOST_SAMPLES = 10**6


def _segmented(rng):
    """A spec of two grids with a gap between them, which concatenate to two runs."""
    first = int(rng.integers(2, 12))
    gap = int(rng.integers(2, 5))
    last = first + gap + int(rng.integers(2, 12))
    step = _pick(rng, [1.0, 0.5])
    return {
        "concat": (
            {"start": 0.0, "stop": first * step, "step": step},
            {"start": (first + gap) * step, "stop": last * step, "step": step},
        ),
        "units": _pick(rng, [None, "m"]),
    }


def value_of(dc, value):
    """A coordinate input built with dc: specs and two-run specs, else as is."""
    if not isinstance(value, dict):
        return value
    if "concat" in value:
        out = dc.core.concat_coords(*(build(dc, x) for x in value["concat"]))
        return out if value["units"] is None else out.set_units(value["units"])
    return build(dc, value)


def _coords(dc, case):
    """The coordinate mapping of a case, built with dc."""
    out = {}
    for name, (dims, value) in case["coords"].items():
        value = value_of(dc, value)
        out[name] = value if dims is None and name in case["dims"] else (dims, value)
    return out


def _with_extras(rng, case, shape):
    """Add a two-run dimension and a text rider, where they fit."""
    coords, dims = dict(case["coords"]), case["dims"]
    if rng.random() < 0.25 and 0 < len(dims) < 3 and np.prod(shape) < 2_000:
        spec = _segmented(rng)
        coords["y"] = (None, spec)
        dims = (*dims, "y")
        size = len(value_of(dascore, spec))
        shape = (*shape, size)
    if rng.random() < 0.2 and dims and "shape" not in case:
        dim = _pick(rng, dims)
        n = shape[dims.index(dim)]
        words = np.array([_pick(rng, ["a", "b", "été", "z1"]) for _ in range(n)])
        coords["label"] = (dim, words)
    return {**case, "coords": coords, "dims": dims}, shape


def _data(kind, shape, seed):
    """Data of a kind and shape, the same for both libraries."""
    rng = np.random.default_rng(seed)
    if kind == "i8":
        return rng.integers(-100, 100, shape)
    if kind == "c16":
        return rng.random(shape) + 1j * rng.random(shape)
    out = rng.random(shape)
    if kind == "nan" and out.size:
        out.flat[rng.integers(0, out.size, max(1, out.size // 10))] = np.nan
    return out.astype("f4") if kind == "f4" else out


def patch_case(seed: int) -> dict:
    """The parts of one patch: coordinates, dims, data, attrs and the form given."""
    rng = np.random.default_rng(seed + 7_919)
    case = mc.manager_case(seed)
    try:
        cm = mc.build_manager(dascore, case)
    except Exception:
        return {"manager": case, "shape": None}
    case, shape = _with_extras(rng, case, tuple(cm.shape))
    return {
        "manager": case,
        "shape": shape,
        "data": _pick(rng, DATA),
        "attrs": _pick(rng, ATTRS),
        "form": _pick(rng, ["mapping", "mapping", "manager"]),
        "seed": seed,
    }


def build_patch(dc, case: dict, lazy=False):
    """
    A case's patch, built with dc as dascore or dasrust; `lazy` gives dasrust's
    its data as a lazy array over the same samples.
    """
    parts = case["manager"]
    if case["shape"] is None:
        return mc.build_manager(dc, parts)
    data = _data(case["data"], case["shape"], case["seed"])
    if lazy and dc is dasrust:
        data = dasrust.LazyArray(np.asarray(data))
    coords = _coords(dc, parts)
    if case["form"] == "manager":
        coords = dc.get_coord_manager(coords, dims=parts["dims"], shape=data.shape)
        return dc.Patch(data=data, coords=coords, attrs=case["attrs"])
    return dc.Patch(data=data, coords=coords, dims=parts["dims"], attrs=case["attrs"])


# Operations: (name, weight, params drawn from dascore's patch, call).


def _dim(rng, patch):
    return _pick(rng, patch.dims) if patch.dims else None


def p_new(rng, patch):
    """Arguments of new/update: data, attrs, dims renamed or coords replaced."""
    choice = rng.random()
    if choice < 0.3:
        return {"data": True}
    if choice < 0.55:
        return {"attrs": _pick(rng, ATTRS[1:])}
    if choice < 0.75 and patch.dims:
        names = list(patch.dims)
        names[int(rng.integers(len(names)))] = "renamed"
        return {"dims": tuple(names)}
    return {"coords": [d for d in patch.dims if rng.random() < 0.8]}


def _new(patch, method, data=False, attrs=None, dims=None, coords=None):
    kwargs = {"attrs": attrs, "dims": dims}
    if data:
        kwargs["data"] = np.asarray(patch.data) * 2
    if coords is not None:
        kwargs["coords"] = {d: patch.coords.get_array(d) for d in coords}
    return getattr(patch, method)(**{k: v for k, v in kwargs.items() if v is not None})


def p_update_attrs(rng, patch):
    """Attributes to update, one sometimes named as a dimension's limit."""
    dim = _dim(rng, patch)
    if dim is not None and rng.random() < 0.2:
        return {f"{dim}_min": 1}
    return _pick(rng, ATTRS[2:])


def p_update_coords(rng, patch):
    """Arguments of update_coords, as a manager's update takes them."""
    out = mc.m_update(rng, patch.coords)
    return {k: v for k, v in out.items() if k != "_private"}


def p_select(rng, patch):
    """Arguments of select or unselect."""
    out = mc.m_query(rng, patch.coords, "select")
    if rng.random() < 0.1:
        out["copy"] = True
    return out


def p_squeeze(rng, patch):
    """A dimension to squeeze, often one of length one."""
    ones = [d for d, n in zip(patch.dims, patch.shape, strict=False) if n == 1]
    return {"dim": _pick(rng, [None, *(ones or [_dim(rng, patch)])])}


def p_append(rng, patch):
    """New dimensions, by name or with a length."""
    if rng.random() < 0.5:
        return {"names": ["new"], "sizes": {}}
    return {"names": [], "sizes": {"new": int(rng.integers(1, 4))}}


def p_units(rng, patch):
    """Units for a coordinate, and sometimes for the data."""
    out = {"coords": mc.m_units(rng, patch.coords)}
    if rng.random() < 0.4:
        out["data_units"] = _pick(rng, ["m/s", "mm/s", "strain", "km"])
    return out


def _units(patch, method, coords, data_units=None):
    given = {} if data_units is None else {"data_units": data_units}
    return getattr(patch, method)(**given, **coords)


def p_flip(rng, patch):
    """Dimensions to flip, with or without their coordinates."""
    return {"dims": mc.m_names(rng, patch.coords)["names"], "flip": rng.random() < 0.7}


def p_get_coord(rng, patch):
    """A coordinate to get, maybe requiring it sorted or evenly sampled."""
    name = mc._named(rng, patch.coords) or "nope"
    return {
        "name": name,
        "require_sorted": bool(rng.random() < 0.3),
        "require_evenly_sampled": bool(rng.random() < 0.3),
    }


def p_from_df(rng, patch):
    """A table of a dimension's labels and a column to interpolate onto it."""
    dim = _dim(rng, patch)
    if dim is None or patch.coords.get_coord(dim).dtype.kind not in "iuf":
        return {"frame": pd.DataFrame({"z": [1.0]}), "units": None}
    labels = np.unique(patch.coords.get_array(dim))
    labels = labels[rng.permutation(len(labels))[: max(2, len(labels) // 3)]]
    frame = pd.DataFrame({dim: labels, "elevation": labels * 2.0 + 1})
    return {"frame": frame, "units": _pick(rng, [None, {"elevation": "m"}])}


def p_broadcast(rng, patch):
    """A shape to broadcast to."""
    return mc.m_broadcast(rng, patch.coords)


def p_none(rng, patch):
    """No arguments."""
    return {}


def _query(patch, method, **kwargs):
    return getattr(patch, method)(**kwargs)


PROPERTIES = ("data", "coords", "dims", "attrs", "shape", "ndim", "size", "dtype")


def _properties(patch):
    """The patch's properties, by name (metadata has no data)."""
    return {x: getattr(patch, x) for x in PROPERTIES if hasattr(patch, x)}


def _to_patch(patch):
    """The patch metadata describes (or a patch's own), holding zeros."""
    return patch.to_patch(np.zeros(patch.shape, dtype=patch.dtype))


PATCH_OPS = (
    ("new", 1, p_new, lambda p, **kw: _new(p, "new", **kw)),
    ("update", 1, p_new, lambda p, **kw: _new(p, "update", **kw)),
    ("update_attrs", 1, p_update_attrs, lambda p, **kw: p.update_attrs(**kw)),
    ("update_coords", 2, p_update_coords, lambda p, **kw: p.update_coords(**kw)),
    ("select", 3, p_select, lambda p, **kw: _query(p, "select", **kw)),
    ("unselect", 1, p_select, lambda p, **kw: _query(p, "unselect", **kw)),
    (
        "order",
        1,
        lambda r, p: mc.m_query(r, p.coords, "order"),
        lambda p, **kw: _query(p, "order", **kw),
    ),
    (
        "transpose",
        1,
        lambda r, p: mc.m_transpose(r, p.coords),
        lambda p, dims: p.transpose(*dims),
    ),
    ("squeeze", 0.5, p_squeeze, lambda p, dim: p.squeeze(dim)),
    (
        "append_dims",
        0.5,
        p_append,
        lambda p, names, sizes: p.append_dims(*names, **sizes),
    ),
    (
        "rename_coords",
        1,
        lambda r, p: mc.m_rename(r, p.coords),
        lambda p, **kw: p.rename_coords(**kw),
    ),
    (
        "set_dims",
        0.5,
        lambda r, p: mc.m_set_dims(r, p.coords),
        lambda p, **kw: p.set_dims(**kw),
    ),
    ("set_units", 0.7, p_units, lambda p, **kw: _units(p, "set_units", **kw)),
    ("convert_units", 0.7, p_units, lambda p, **kw: _units(p, "convert_units", **kw)),
    ("simplify_units", 0.3, p_none, lambda p: p.simplify_units()),
    (
        "drop_coords",
        1,
        lambda r, p: mc.m_names(r, p.coords),
        lambda p, names: p.drop_coords(*names),
    ),
    ("drop_private_coords", 0.5, p_none, lambda p: p.drop_private_coords()),
    (
        "sort_coords",
        0.7,
        lambda r, p: mc.m_sort(r, p.coords),
        lambda p, names, reverse: p.sort_coords(*names, reverse=reverse),
    ),
    (
        "snap_coords",
        0.7,
        lambda r, p: mc.m_snap(r, p.coords),
        lambda p, names, **kw: p.snap_coords(*names, **kw),
    ),
    ("flip", 0.7, p_flip, lambda p, dims, flip: p.flip(*dims, flip_coords=flip)),
    ("get_coord", 0.5, p_get_coord, lambda p, name, **kw: p.get_coord(name, **kw)),
    (
        "get_array",
        0.3,
        lambda r, p: {"name": mc._named(r, p.coords) or "nope"},
        lambda p, name: p.get_array(name),
    ),
    (
        "get_axis",
        0.3,
        lambda r, p: {"dim": _dim(r, p) or "nope"},
        lambda p, dim: p.get_axis(dim),
    ),
    (
        "coords_from_df",
        0.5,
        p_from_df,
        lambda p, frame, units: p.coords_from_df(frame, units=units),
    ),
    (
        "make_broadcastable_to",
        0.5,
        p_broadcast,
        lambda p, shape, drop_coords: p.make_broadcastable_to(shape, drop_coords),
    ),
    ("equals", 0.3, p_none, lambda p: (p.equals(p), p.equals(p.transpose()))),
    ("get_patch_name", 0.3, p_none, lambda p: p.get_patch_name()),
    # dascore describes lazy data unread (TestUnread::test_repr_reads_nothing)
    ("__repr__", 0.3, p_none, lambda p: repr(p.load())),
    ("properties", 0.3, p_none, _properties),
    ("drop_data", 0.3, p_none, lambda p: p.drop_data()),
    ("to_patch", 0.3, p_none, _to_patch),
)
PATCH_BY_NAME = {op[0]: op for op in PATCH_OPS}


def _patch_of(result):
    """The patch a chain goes on with, or None."""
    return result if isinstance(result, dascore.PatchMeta) else None


def patch_chain(seed: int):
    """A patch case and the operations to run on it, drawn from dascore's."""
    rng = np.random.default_rng(seed + 15_485_863)
    case = patch_case(seed)
    if case["shape"] is None:
        return case, []
    try:
        patch = build_patch(dascore, case)
    except Exception:
        return case, []
    weights = np.array([op[1] for op in PATCH_OPS], dtype=float)
    steps = []
    for _ in range(int(rng.integers(1, 6))):
        op = PATCH_OPS[int(rng.choice(len(PATCH_OPS), p=weights / weights.sum()))]
        params = op[2](rng, patch)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = op[3](patch, **copy.deepcopy(params))
        except Exception:
            steps.append((op[0], params))
            break
        steps.append((op[0], params))
        patch = _patch_of(result)
        if patch is None or patch.size > MOST_SAMPLES:
            break
    return case, steps


def run_patch_chain(dc, case, steps, lazy=False):
    """
    Build the case with dc and run each step, keeping every result; a step
    that raises ends the chain with its exception. `lazy` builds dasrust's
    patch over lazy data.
    """
    patch = build_patch(dc, case, lazy)
    out = [patch]
    for name, params in steps:
        try:
            result = PATCH_BY_NAME[name][3](patch, **copy.deepcopy(params))
        except Exception as exc:
            out.append(exc)
            break
        out.append(result)
        patch = _patch_of(result)
        if patch is None:
            break
    return out
