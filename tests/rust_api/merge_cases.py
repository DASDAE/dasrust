"""
Seeded cases for a merge: one or two stations' members along time or
distance, touching, overlapping or a gap apart and given out of order.
Time is held in each family the planner reads (datetimes of two units,
durations, float seconds and integers), distance ascending or descending
in metres or no units, a member now and then starting a fraction of a
sample off the grid. Members are one trace, several channels, or
`(distance, time)` and `(time, distance)` patches, now and then one
transposed; outputs now and then have 16 members or more, and a value
selection along the dimension now and then comes first.
"""

import numpy as np

import dasrust

START = np.datetime64("2024-01-02T00:00:00", "ns")
# each family's step, and how a member's start is spelled from its offset
FAMILIES = {
    "datetime64[ns]": np.timedelta64(10_000_000, "ns"),
    "datetime64[us]": np.timedelta64(10_000, "us"),
    "timedelta64[ns]": np.timedelta64(10_000_000, "ns"),
    "float": 0.25,
    "int": 1,
}


def _pick(rng, options):
    return options[int(rng.integers(len(options)))]


def _labels(family, first, count, step, jitter):
    """A family's labels from sample `first`, `jitter` of a step late."""
    if family == "int":
        return np.arange(first, first + count, dtype=np.int64)
    if family == "float":
        return (first + jitter + np.arange(count)) * step
    shift = (np.timedelta64(1, "ns") * round(jitter * 10_000_000)).astype(step.dtype)
    begin = step * first + shift
    if family.startswith("datetime"):
        begin = START.astype(family) + begin
    return dasrust.get_coord(start=begin, step=step, shape=(count,)).values


# each layout's dimensions, and how many labels the one not merged holds
LAYOUTS = {
    "trace": (("channel", "time"), 1),
    "channels": (("channel", "time"), 3),
    "distance": (("distance",), 0),
    "distance-time": (("distance", "time"), 3),
    "time-distance": (("time", "distance"), 3),
}


def _member(rng, dim, family, layout, first, count, jitter):
    """One member: its labels along `dim` from sample `first`, the other
    dimension fixed, valued by sample number, and by 1000 a row across it.
    """
    dims, others = LAYOUTS[layout]
    if dim == "time":
        along = _labels(family, first, count, FAMILIES[family], jitter)
    else:
        sign = -1.0 if family == "down" else 1.0
        along = sign * (first + jitter + np.arange(count, dtype=np.float64))
    fixed = {
        "channel": np.arange(others),
        "distance": np.arange(others) * 1.0,
        "time": START + np.arange(others) * np.timedelta64(1, "s"),
    }
    coords = {name: along if name == dim else fixed[name] for name in dims}
    shape = tuple(len(coords[name]) for name in dims)
    axis, rows = dims.index(dim), np.indices(shape)
    data = (first + rows[axis]).astype(np.float32)
    if len(dims) == 2:
        data += 1000 * rows[1 - axis]
    patch = dasrust.Patch(data=data, coords=coords, dims=dims)
    if len(dims) == 2 and rng.random() < 0.1:
        patch = patch.transpose(*dims[::-1])
    return patch


def merge_case(seed):
    """
    The members, the dimension merged and the selection made first, of
    the seed's case.
    """
    rng = np.random.default_rng(seed)
    dim = "time" if rng.random() < 0.7 else "distance"
    family = _pick(rng, list(FAMILIES)) if dim == "time" else _pick(rng, ["up", "down"])
    units = _pick(rng, [None, "m"]) if dim == "distance" else None
    layouts = ["distance", "distance-time", "time-distance"]
    if dim == "time":
        layouts = ["trace", "channels", "distance-time", "time-distance"]
    layout = _pick(rng, layouts)
    size = (16, 20) if rng.random() < 0.1 else (2, 6)
    patches = []
    for station in ("A", "B")[: int(rng.integers(1, 3))]:
        first = int(rng.integers(0, 5))
        for _ in range(int(rng.integers(*size))):
            count = int(rng.integers(3, 12))
            off = family != "int" and rng.random() < 0.2
            jitter = _pick(rng, [-0.15, 0.15]) if off else 0
            patch = _member(rng, dim, family, layout, first, count, jitter)
            patch = patch.update_attrs(station=station)
            patches.append(patch.set_units(distance=units) if units else patch)
            first += count + _pick(rng, [0, 0, 0, -1, -3, 3])
    patches = [patches[k] for k in rng.permutation(len(patches))]
    selected = {}
    if rng.random() < 0.3:
        labels = np.sort(np.concatenate([p.get_coord(dim).values for p in patches]))
        quarter = len(labels) // 4
        selected = {dim: (labels[quarter], labels[3 * quarter])}
    return patches, dim, selected
