"""The ledger's rows: each times one call against dascore and against daso3."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np


def _nothing(dc):
    """No setup."""


@dataclass(frozen=True)
class Row:
    """One measured call: `setup(dc)` builds its input, `call(dc, input)` is timed."""

    name: str
    call: Callable[[Any, Any], Any]
    setup: Callable[[Any], Any] = _nothing


def _grid(dc):
    """One million float64 labels on a grid."""
    return np.arange(1_000_000) * 0.25


def _labels(dc):
    """One million sorted labels on no grid."""
    rng = np.random.default_rng(0)
    return np.cumsum(rng.random(1_000_000) + 0.5)


def _float32_labels(dc):
    """One million sorted float32 labels on no grid."""
    rng = np.random.default_rng(0)
    return np.cumsum(rng.random(1_000_000) + 0.5).astype(np.float32)


def _grid_coord(dc):
    return dc.core.get_coord(start=0.0, stop=250_000.0, step=0.25)


def _grid_pair(dc):
    """Two exact grids of 10^7 samples, half overlapping."""
    one = dc.core.get_coord(start=0, stop=10_000_000, step=1)
    return one, dc.core.get_coord(start=5_000_000, stop=15_000_000, step=1)


def _manager(dc):
    """The example patch's coordinates, in dc's manager, and a later time."""
    coords = dc_example().coords
    time, distance = coords.get_array("time"), coords.get_array("distance")
    dims = ("distance", "time")
    cm = dc.get_coord_manager({"time": time, "distance": distance}, dims)
    return cm, time + np.timedelta64(1, "s")


def dc_example():
    """The example patch of dascore, which both libraries' managers are built from."""
    import dascore  # noqa: PLC0415 (rows take the library as an argument)

    return dascore.get_example_patch()


def _repeat(n, call):
    for _ in range(n):
        call()


def _example(dc):
    """The example patch, in dc's class."""
    return dc.get_example_patch()


def _arrays(dc):
    """The example patch's data and its coordinates as arrays, with a rider."""
    patch = dc_example()
    distance = patch.get_array("distance")
    coords = {
        "time": patch.get_array("time"),
        "distance": distance,
        "lat": ("distance", np.linspace(0, 1, len(distance))),
    }
    return patch.data, coords


def _six(dc):
    """The example patch with six coordinates: the dims and four riders."""
    patch = dc.get_example_patch()
    shape, n = patch.shape, patch.shape[0]
    return patch.update_coords(
        lat=("distance", np.linspace(0, 1, n)),
        lon=("distance", np.linspace(5, 6, n)),
        quality=(("distance", "time"), np.zeros(shape)),
        _index=("time", np.arange(shape[1])),
    )


def _gate(name, call):
    """A row timing a gate function on the example patch."""
    return Row(
        f"{name} on the example patch", call=lambda dc, p: call(p), setup=_example
    )


# The gate subset, each in its first form of tests/proc/test_gate.py.
GATE = {
    "pass_filter": lambda p: p.pass_filter(time=(None, 50)),
    "decimate": lambda p: p.decimate(time=2),
    "resample": lambda p: p.resample(time=np.timedelta64(8, "ms")),
    "interpolate": lambda p: p.interpolate(time=p.get_array("time")[::3]),
    "detrend": lambda p: p.detrend("time"),
    "demean": lambda p: p.demean("time"),
    "taper": lambda p: p.taper(time=0.05),
    "normalize": lambda p: p.normalize("time"),
    "standardize": lambda p: p.standardize("time"),
    "dft": lambda p: p.dft("time"),
    "idft": lambda p: p.dft("time").idft(),
    "hilbert": lambda p: p.hilbert("time"),
    "envelope": lambda p: p.envelope("time"),
    "differentiate": lambda p: p.differentiate("time"),
    "integrate": lambda p: p.integrate("time"),
    "mean": lambda p: p.mean("time"),
    "sum": lambda p: p.sum("time"),
    "max": lambda p: p.max("time"),
    "min": lambda p: p.min("time"),
    "std": lambda p: p.std("time"),
    "rolling": lambda p: p.rolling(time=0.02).mean(),
    "roll": lambda p: p.roll(time=5, samples=True),
    "pad": lambda p: p.pad(time=10, samples=True),
    "fillna": lambda p: p.fillna(0),
    "dropna": lambda p: p.dropna("time"),
    "where": lambda p: p.where(p > 0),
}


ROWS = (
    Row("get_example_patch", call=lambda dc, _: dc.get_example_patch()),
    Row(
        "get_coord(data=1e6 float64 grid)",
        call=lambda dc, data: dc.core.get_coord(data=data),
        setup=_grid,
    ),
    Row(
        "get_coord(data=1e6 labels)",
        call=lambda dc, data: dc.core.get_coord(data=data),
        setup=_labels,
    ),
    Row(
        "get_coord(data=1e6 float32 labels)",
        call=lambda dc, data: dc.core.get_coord(data=data),
        setup=_float32_labels,
    ),
    Row(
        "select on a 1e6 grid",
        call=lambda dc, coord: coord.select((1000.0, 200_000.0)),
        setup=_grid_coord,
    ),
    Row(
        "align_to of two 1e7 exact grids",
        call=lambda dc, pair: pair[0].align_to(pair[1]),
        setup=_grid_pair,
    ),
    Row(
        "1e6 grid values",
        call=lambda dc, coord: coord.update(min=1.0).values,
        setup=_grid_coord,
    ),
    Row(
        "CoordManager.update(time=...) on the example coords",
        call=lambda dc, state: state[0].update(time=state[1]),
        setup=_manager,
    ),
    Row(
        "CoordManager.to_summary_dict() on the example coords",
        call=lambda dc, state: state[0].to_summary_dict(),
        setup=_manager,
    ),
    Row(
        "1000 coord_map['time'] accesses",
        call=lambda dc, state: _repeat(1000, lambda: state[0].coord_map["time"]),
        setup=_manager,
    ),
    Row(
        "1000 get_array('time') calls",
        call=lambda dc, state: _repeat(1000, lambda: state[0].get_array("time")),
        setup=_manager,
    ),
    Row(
        "Patch(data, coords={3 arrays}, dims)",
        call=lambda dc, given: dc.Patch(
            data=given[0], coords=given[1], dims=("distance", "time")
        ),
        setup=_arrays,
    ),
    Row(
        "Patch(data, coords=manager)",
        call=lambda dc, p: dc.Patch(data=p.data, coords=p.coords),
        setup=_example,
    ),
    Row(
        "select(time=...) on the example patch",
        call=lambda dc, p: p.select(time=(None, p.get_array("time")[100])),
        setup=_example,
    ),
    Row(
        "transpose() on the example patch",
        call=lambda dc, p: p.transpose(),
        setup=_example,
    ),
    *(_gate(name, call) for name, call in GATE.items()),
    Row(
        "dft then idft on the example patch",
        call=lambda dc, p: p.dft("time").idft(),
        setup=_example,
    ),
    Row(
        "dft then idft with six coordinates",
        call=lambda dc, p: p.dft("time").idft(),
        setup=_six,
    ),
)
