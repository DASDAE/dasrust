"""
Seeded patches for processing: signals on grids, as DAS data are.

A case has a time dimension (datetime or float seconds, sometimes of two
runs), usually a distance dimension (a grid, or uneven labels) and
sometimes a third; riders along distance and time; float data, sometimes
float32 or holding NaN; and data units.
"""

import dascore
import numpy as np

import dasrust
from core.coord_cases import _pick
from core.patch_cases import value_of

LENGTHS = [16, 33, 64, 200]
CHANNELS = [3, 8, 20]


def _time(rng):
    """A time axis: a datetime or float-second grid, sometimes of two runs."""
    n, seconds = _pick(rng, LENGTHS), _pick(rng, [0.004, 0.01, 0.002])
    if rng.random() < 0.6:
        start = np.datetime64("2020-01-01T00:00:00", "ns")
        step = np.timedelta64(int(seconds * 1e9), "ns")
    else:
        start, step = _pick(rng, [0.0, 12.5]), seconds
    if rng.random() < 0.2:
        half = n // 2
        later = start + step * (half + 5)
        runs = (
            {"start": start, "stop": start + step * half, "step": step},
            {"start": later, "stop": later + step * (n - half), "step": step},
        )
        return {"concat": runs, "units": None}
    return start + np.arange(n) * step


def _distance(rng):
    """A distance axis: a grid in m or ft, or uneven labels."""
    n = _pick(rng, CHANNELS)
    if rng.random() < 0.15:
        return np.cumsum(rng.random(n) + 0.5), "m"
    step = _pick(rng, [1.0, 2.5, 10.0])
    return _pick(rng, [0.0, 100.0]) + np.arange(n) * step, _pick(rng, ["m", "m", "ft"])


def signal_case(seed: int) -> dict:
    """The parts of one patch to process, as plain values."""
    rng = np.random.default_rng(seed + 104_723)
    coords = {"time": _time(rng)}
    dims = ("time",)
    if rng.random() < 0.85:
        distance, units = _distance(rng)
        coords["distance"] = {"data": distance, "units": units}
        dims = ("time", "distance") if rng.random() < 0.3 else ("distance", "time")
        if rng.random() < 0.4:
            coords["lat"] = ("distance", rng.random(len(distance)))
        if rng.random() < 0.3:
            coords["z"] = np.arange(_pick(rng, [2, 3])) * 5.0
            dims = (*dims, "z")
    shape = tuple(len(value_of(dascore, coords[d])) for d in dims)
    if rng.random() < 0.2:
        coords["_index"] = ("time", np.arange(shape[dims.index("time")]))
    data = rng.standard_normal(shape)
    if rng.random() < 0.15:
        data = data.astype(np.float32)
    if rng.random() < 0.15 and data.size:
        data.flat[rng.integers(0, data.size, max(1, data.size // 20))] = np.nan
    attrs = {"data_units": _pick(rng, ["m/s", "strain", None])}
    return {"coords": coords, "dims": dims, "data": data, "attrs": attrs}


def build_signal(dc, case: dict, lazy=False):
    """
    A case's patch, built with dc as dascore or dasrust; `lazy` gives dasrust's
    its data as a lazy array over the same samples.
    """
    coords = {name: value_of(dc, value) for name, value in case["coords"].items()}
    data = case["data"].copy()
    if lazy and dc is dasrust:
        data = dasrust.LazyArray(data)
    return dc.Patch(data=data, coords=coords, dims=case["dims"], attrs=case["attrs"])


def rate(patch, dim):
    """Samples per unit of a dimension (per second for time)."""
    return 1 / dascore.to_float(patch.get_coord(dim).step)


def span(patch, dim):
    """A dimension's step, as its coordinate states it."""
    return patch.get_coord(dim).step
