"""The ledger's rows: each times one call against dascore and against daso3."""

import functools
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import spools

# Where rows reading files write them, once; DASO3_BENCH_DATA moves it.
DATA = Path(os.environ.get("DASO3_BENCH_DATA", Path(__file__).parents[1] / ".scratch"))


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
# Each lazy fill row fills 100 by 100,000 float32 samples (40 MB), cut into
# members.
_LAZY_SHAPE = (100, 100_000)


def _is_daso3(dc) -> bool:
    return dc.__name__ == "daso3"


def _memory_members(count):
    """Setup: arrays in memory laid end to end along time, `count` of them."""

    def setup(dc):
        rng = np.random.default_rng(0)
        width = _LAZY_SHAPE[1] // count
        arrays = [rng.random((_LAZY_SHAPE[0], width), np.float32) for _ in range(count)]
        for array in arrays:
            array.flags.writeable = False
        if not _is_daso3(dc):
            return arrays
        parts = [dc.lazy.array.LazyArray(x) for x in arrays]
        return dc._engine.lazy_concat(parts, axis=1)

    return setup


def _fill_memory(dc, state):
    """
    daso3 fills its lazy join; dascore concatenates the arrays, as it
    streams loaded patches into one buffer.
    """
    if _is_daso3(dc):
        return np.asarray(state[...])
    return np.concatenate(state, axis=1)


def _file_recipe(count):
    """The recipe of `count` DASDAE files laid end to end along time."""
    import dascore  # noqa: PLC0415 (rows take the library as an argument)
    from dascore.lazy.recipe import Recipe, concat  # noqa: PLC0415

    folder = DATA / "bench-lazy" / f"files-{count}"
    width = _LAZY_SHAPE[1] // count
    paths = [folder / f"{i:03d}.h5" for i in range(count)]
    if not all(x.exists() for x in paths):
        folder.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(0)
        start = np.datetime64("2024-01-01")
        for i, path in enumerate(paths):
            time = start + (np.arange(width) + i * width) * np.timedelta64(1, "ms")
            coords = {"distance": np.arange(_LAZY_SHAPE[0]), "time": time}
            data = rng.random((_LAZY_SHAPE[0], width), np.float32)
            patch = dascore.Patch(data=data, coords=coords, dims=("distance", "time"))
            dascore.write(patch, path, "DASDAE")
    sources = [dascore.read(x)[0]._source for x in paths]
    return concat([Recipe.from_source(x) for x in sources], axis=1)


def _file_members(count):
    """Setup: the library's lazy array of `count` file members."""
    return lambda dc: dc.lazy.array.LazyArray(_file_recipe(count))


def _fill(dc, lazy):
    """A fill: daso3's of a fresh view, as its array is read once and held."""
    return np.asarray(lazy[...] if _is_daso3(dc) else lazy)


def _data_then_selects(dc, recipe):
    """
    `.data` of a one-file array, then 100 windows of it: daso3 reads once
    and slices what it holds, dascore's lazy windows each read again.
    """
    if _is_daso3(dc):
        array = dc.lazy.array.LazyArray(recipe)
        np.asarray(array)
        return [np.asarray(array[i : i + 10]) for i in range(100)]
    np.asarray(dc.lazy.array.LazyArray(recipe))
    return [np.asarray(dc.lazy.array.LazyArray(recipe[i : i + 10])) for i in range(100)]


def _example_file():
    """A DASDAE file of dascore's example patch, written once."""
    import dascore  # noqa: PLC0415 (rows take the library as an argument)

    path = DATA / "bench-lazy" / "example.h5"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        dascore.write(dascore.get_example_patch(), path, "DASDAE")
    return path


@functools.cache
def _stored():
    """The example file's patch, as dascore read it once."""
    import dascore  # noqa: PLC0415 (rows take the library as an argument)

    return dascore.read(_example_file())[0]


def _read_patch(dc, lazy):
    """
    The example file's patch, nothing read: daso3's lazy over its source, as
    a reader builds one; dascore's lazy patch, or the patch it read.
    """
    from dascore.utils.identity import operation_context  # noqa: PLC0415

    stored = _stored()
    if not _is_daso3(dc):
        return stored.set_backend("lazy") if lazy else stored
    with operation_context():
        return dc.Patch(
            data=dc.LazyArray(stored._source),
            coords=stored.coords,
            attrs=stored.attrs,
            source=stored._source,
        )


def _file_patch(lazy):
    """Setup: the example file's patch, dascore's eager or lazy."""
    return lambda dc: _read_patch(dc, lazy)


def _data_then_patch_selects(dc, lazy):
    """Read a lazy patch once, then take 100 windows of it, each `.data`."""
    patch = _read_patch(dc, lazy)
    patch = patch.load() if lazy else patch
    patch.data
    return [patch.select(time=(i, i + 10), samples=True).data for i in range(100)]


def _q20k(dc):
    """Setup: the 20k-file directory's path for dc's copy of the index."""
    return spools.q20k()[dc.__name__]


def _q20k_spool(dc):
    """Setup: a spool of the 20k-file directory, indexed rows read twice."""
    spool = dc.spool(_q20k(dc))
    spool[0], spool[1]
    return spool


_HOUR = np.datetime64("2024-01-01T01:00:00", "ns")


def _station_hour(dc, spool):
    """One station's patches over one hour, as a frame."""
    hour = (_HOUR, _HOUR + np.timedelta64(3600, "s"))
    return spool.select(station="S042", time=hour).get_contents()


def _memory_spool(dc):
    """Setup: a spool of 5k patches in memory, its contents built."""
    spool = dc.spool(spools.memory_patches(dc))
    spool.get_contents()
    return spool


def _memory_select(dc, spool):
    """One of 50 stations over half an hour of the memory spool, as a frame."""
    span = (_HOUR, _HOUR + np.timedelta64(1800, "s"))
    return spool.select(station="S007", time=span).get_contents()


def _filtered(dc, patch):
    """pass_filter on a fresh lazy patch, read and computed."""
    patch = _read_patch(dc, lazy=True)
    out = patch.pass_filter(time=(None, 50))
    return out.data if _is_daso3(dc) else out.load().data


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
    *(
        Row(f"lazy fill of {n} memory members", _fill_memory, _memory_members(n))
        for n in (1, 10, 100)
    ),
    *(
        Row(f"lazy fill of {n} file members", _fill, _file_members(n))
        for n in (1, 10, 100)
    ),
    Row(
        "lazy .data then 100 selects of one file",
        call=_data_then_selects,
        setup=lambda dc: _file_recipe(1),
    ),
    Row(
        "lazy patch select(time=...), dascore's read patch",
        call=lambda dc, p: p.select(time=(None, p.get_array("time")[100])),
        setup=_file_patch(lazy=False),
    ),
    Row(
        "lazy patch select(time=...), dascore's lazy patch",
        call=lambda dc, p: p.select(time=(None, p.get_array("time")[100])),
        setup=_file_patch(lazy=True),
    ),
    Row(
        "lazy patch transpose(), dascore's read patch",
        call=lambda dc, p: p.transpose(),
        setup=_file_patch(lazy=False),
    ),
    Row(
        "lazy patch .data then 100 selects, dascore's lazy patch loaded",
        call=lambda dc, _: _data_then_patch_selects(dc, lazy=True),
    ),
    Row(
        "lazy patch pass_filter read, dascore's lazy patch loaded",
        call=_filtered,
    ),
    Row(
        "q20k open and get_contents",
        call=lambda dc, path: dc.spool(path).get_contents(),
        setup=_q20k,
    ),
    Row("q20k select station+hour", call=_station_hour, setup=_q20k_spool),
    Row("q20k spool[i]", call=lambda dc, spool: spool[10_000], setup=_q20k_spool),
    Row(
        "memory 5k spool and get_contents",
        call=lambda dc, patches: dc.spool(patches).get_contents(),
        setup=spools.memory_patches,
    ),
    Row("memory 5k select", call=_memory_select, setup=_memory_spool),
)
