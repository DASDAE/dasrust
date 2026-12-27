"""The ledger's rows: each times one call against dascore and against dasrust."""

import functools
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import formats
import numpy as np
import pandas as pd
import spools
from spools import DATA


def _nothing(dc, state=None):
    """No setup, or nothing to put back."""


@dataclass(frozen=True)
class Row:
    """
    One measured call: `setup(dc)` builds its input once, `reset(dc, input)`
    runs untimed before each call, and `call(dc, input)` is timed, its time
    divided by `per`. `earlier` is the earlier engine's time in seconds,
    where it measured the same thing.
    """

    name: str
    call: Callable[[Any, Any], Any]
    setup: Callable[[Any], Any] = _nothing
    reset: Callable[[Any, Any], Any] = _nothing
    per: int = 1
    earlier: float | None = None

    @property
    def resets(self) -> bool:
        """Whether the row puts its input back before each call."""
        return self.reset is not _nothing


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


def _unordered(dc):
    """One million unordered float64 labels, in dc's coordinate."""
    rng = np.random.default_rng(0)
    return dc.core.get_coord(data=rng.random(1_000_000))


def _jittered(dc):
    """One million sorted labels, each within 1e-5 of a 0.25 grid."""
    rng = np.random.default_rng(0)
    return np.arange(1_000_000) * 0.25 + rng.uniform(-1e-5, 1e-5, 1_000_000)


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


def _is_dasrust(dc) -> bool:
    return dc.__name__ == "dasrust"


def _memory_members(count):
    """Setup: arrays in memory laid end to end along time, `count` of them."""

    def setup(dc):
        rng = np.random.default_rng(0)
        width = _LAZY_SHAPE[1] // count
        arrays = [rng.random((_LAZY_SHAPE[0], width), np.float32) for _ in range(count)]
        for array in arrays:
            array.flags.writeable = False
        if not _is_dasrust(dc):
            return arrays
        parts = [dc.lazy.array.LazyArray(x) for x in arrays]
        return dc._engine.lazy_concat(parts, axis=1)

    return setup


def _fill_memory(dc, state):
    """
    DASRust fills its lazy join; dascore concatenates the arrays, as it
    streams loaded patches into one buffer.
    """
    if _is_dasrust(dc):
        return np.asarray(state[...])
    return np.concatenate(state, axis=1)


def _file_recipe(count, shared=False):
    """
    The recipe of `count` DASDAE files laid end to end along time; shared,
    the first of them `count` times over, every member reading one source.
    """
    import dascore  # noqa: PLC0415 (rows take the library as an argument)
    from dascore._lazy.recipe import concat  # noqa: PLC0415
    from dascore.extensions import Recipe  # noqa: PLC0415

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
    members = [Recipe.from_source(x) for x in sources]
    return concat(members[:1] * count if shared else members, axis=1)


def _lazy_class(dc):
    """The library's lazy-array class, which takes a dascore recipe."""
    from dascore.extensions import LazyArray  # noqa: PLC0415

    return dc.LazyArray if _is_dasrust(dc) else LazyArray


def _from_recipe(dc, recipe):
    """The library's lazy array of a dascore recipe."""
    return _lazy_class(dc)(recipe)


def _built(dc, state):
    """The lazy array of a recipe, by the class setup chose."""
    cls, recipe = state
    return cls(recipe)


# Setup: each case's dascore recipe. The row times the lazy array made from
# it, which dasrust decodes and dascore wraps.
_RECIPES = {
    "one member": lambda dc: _file_recipe(1),
    "100 members": lambda dc: _file_recipe(100),
    "100 members sharing one source": lambda dc: _file_recipe(100, shared=True),
    "a sliced recipe": lambda dc: _file_recipe(100)[10:90, 12_345:87_655],
    "a transposed recipe": lambda dc: _file_recipe(100).transpose(),
}


def _file_members(count):
    """Setup: the library's lazy array of `count` file members."""
    return lambda dc: _from_recipe(dc, _file_recipe(count))


def _fill(dc, lazy):
    """A fill: dasrust's of a fresh view, as its array is read once and held."""
    return np.asarray(lazy[...] if _is_dasrust(dc) else lazy)


def _data_then_selects(dc, recipe):
    """
    `.data` of a one-file array, then 100 windows of it: dasrust reads once
    and slices what it holds, dascore's lazy windows each read again.
    """
    if _is_dasrust(dc):
        array = _from_recipe(dc, recipe)
        np.asarray(array)
        return [np.asarray(array[i : i + 10]) for i in range(100)]
    np.asarray(_from_recipe(dc, recipe))
    return [np.asarray(_from_recipe(dc, recipe[i : i + 10])) for i in range(100)]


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
    The example file's patch, nothing read: dasrust's lazy over its source, as
    a reader builds one; dascore's lazy patch, or the patch it read.
    """
    from dascore.utils.identity import operation_context  # noqa: PLC0415

    stored = _stored()
    if not _is_dasrust(dc):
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
_MS = np.timedelta64(1_000_000, "ns")


def _station_hour(dc, spool):
    """One station's patches over one hour, as a frame."""
    hour = (_HOUR, _HOUR + np.timedelta64(3600, "s"))
    return spool.select(station="S042", time=hour).get_contents()


# 20 three-minute windows, each reaching four files of every station
_CUT_STARTS = (
    spools.START + np.arange(20) * np.timedelta64(600, "s") + np.timedelta64(30, "s")
)
_CUT_ENDS = _CUT_STARTS + np.timedelta64(180, "s")


def _cut_windows(dc, spool):
    """The windows cut from every station, each joined across its files."""
    windows = np.stack([_CUT_STARTS, _CUT_ENDS], axis=1)
    return spool.cut(time=windows).get_contents()


def _cut_annotations(dc, spool):
    """The windows as an annotation set's ranges, cut the same way."""
    frame = pd.DataFrame({"time_min": _CUT_STARTS, "time_max": _CUT_ENDS})
    ranges = dc.AnnotationSet(frame, dims=("distance", "time"))
    return spool.cut(ranges).get_contents()


def _iterated(dc, spool):
    """Every patch the spool hands out, one at a time."""
    for _ in spool:
        pass


def _q20k_enriched(dc):
    """Setup: the 20k-file spool enriched from the example inventory, which
    describes each file under the key given, read at the first patch.
    """
    inventory = dc.examples.inventory_patch_pair()[1]
    spool = _q20k_spool(dc).enrich(inventory, acquisition_key="DAS.R2D1..RAW")
    spool[0]
    return spool


def _q20k_zoned(dc):
    """Setup: the 20k-file spool enriched from the example inventory, its
    zones meeting between each file's second and third channel, under the
    key the files do not state; nothing is read.
    """
    from dascore.core.inventory import OpticalPathLabel  # noqa: PLC0415

    inventory = dc.examples.inventory_patch_pair()[1]
    path = inventory.networks[0].fiber_arrays[0].optical_paths[0]
    zones = [
        OpticalPathLabel(distance_min=lo, distance_max=hi, group="zone", value=value)
        for lo, hi, value in ((100.0, 101.5, "north"), (101.5, 400.0, "south"))
    ]
    labels = [x for x in path.labels if x.group != "zone"] + zones
    inventory = inventory.replace(path, path.new(labels=tuple(labels)))
    return _q20k_spool(dc).enrich(inventory, acquisition_key="DAS.R2D1..RAW")


def _memory_spool(dc):
    """Setup: a spool of 5k patches in memory, its contents built."""
    spool = dc.spool(spools.memory_patches(dc))
    spool.get_contents()
    return spool


def _memory_select(dc, spool):
    """One of 50 stations over half an hour of the memory spool, as a frame."""
    span = (_HOUR, _HOUR + np.timedelta64(1800, "s"))
    return spool.select(station="S007", time=span).get_contents()


def _record(dc):
    """Setup: a spool of one record of five and a half hours at 1 kHz."""
    count = 20_000_000
    time = dc.get_coord(start=spools.START, step=_MS, shape=(count,))
    data = np.broadcast_to(np.float32(0), (count,))
    return dc.spool(dc.Patch(data=data, coords={"time": time}, dims=("time",)))


def _record_windows(dc, spool):
    """1,440 windows of ten seconds, one after another, as a frame."""
    starts = spools.START + np.arange(1_440) * 13_888 * _MS
    windows = np.stack([starts, starts + 10_000 * _MS], axis=1)
    return spool.select(time=windows).get_contents()


def _filtered(dc, patch):
    """pass_filter on a fresh lazy patch, read and computed."""
    patch = _read_patch(dc, lazy=True)
    out = patch.pass_filter(time=(None, 50))
    return out.data if _is_dasrust(dc) else out.load().data


def _union(dc, spool):
    """The union of two stations' hours, as a frame."""
    hour = (_HOUR, _HOUR + np.timedelta64(3600, "s"))
    one = spool.select(station="S042", time=hour)
    return (one + spool.select(station="S043", time=hour)).get_contents()


def _chunk50k(dc):
    """Setup: a spool of the 50k-source index, its contents built."""
    spool = dc.spool(spools.chunk50k()[dc.__name__])
    spool.get_contents()
    return spool


@functools.cache
def _archives():
    return spools.upd30k()


def _update(dc, root):
    return dc.spool(root).update(progress=None)


def _update_row(kind: str, change: str, earlier: float) -> Row:
    """An update of the 30k archive after one change, the index put back first."""
    return Row(
        f"update at 30k, {change}",
        call=lambda dc, archive: _update(dc, archive.root),
        setup=lambda dc: _archives()[dc.__name__],
        reset=lambda dc, archive: archive.change(kind),
        earlier=earlier,
    )


def _formats_dasdae(dc):
    return formats.files(formats.dasdae()[dc.__name__])


def _read_all(dc, path):
    return [x.data for x in dc.read(path)]


def _read_readable(dc, path):
    """A file's patches' data, or nothing for a file a read refuses."""
    return None if path.name in formats.UNREADABLE else _read_all(dc, path)


def _indexed(folder):
    """Setup: a spool of the library's copy of a directory, indexed."""

    def setup(dc):
        spool = dc.spool(folder()[dc.__name__]).update(progress=None)
        spool.get_contents()
        return spool

    return setup


def _filled(dc, spool):
    """Every patch of a spool, its data read."""
    return [x.data for x in spool]


def _reader_rows(
    name: str, folder, count: int, earlier=(None, None, None), unread: int = 0
) -> list:
    """
    get_format, scan and read of each file in a directory, and its spool's
    fill; the read leaves out the `unread` files a read refuses.
    """

    def setup(dc):
        return formats.files(folder()[dc.__name__])

    each = {
        "get_format": (lambda dc, x: dc.get_format(x), count),
        "scan": (lambda dc, x: dc.scan(x, progress=None), count),
        "read": (_read_readable, count - unread),
    }
    rows = [
        Row(
            f"{name} {verb} per file",
            call=lambda dc, paths, how=how: [how(dc, x) for x in paths],
            setup=setup,
            per=per,
            earlier=before,
        )
        for (verb, (how, per)), before in zip(each.items(), earlier, strict=True)
    ]
    return [*rows, Row(f"{name} spool fill", call=_filled, setup=_indexed(folder))]


def _registry(name):
    return functools.partial(formats.registry, name)


def _fresh_index(name: str, folder, earlier=None) -> Row:
    """A fresh index of a directory, its old index removed first."""
    return Row(
        name,
        call=_update,
        setup=lambda dc: folder()[dc.__name__],
        reset=lambda dc, root: spools.unindexed(root),
        earlier=earlier,
    )


def _selected_data(dc, spool):
    """One patch of a spool, a window of it, its data."""
    return spool[200].select(time=(100, 1100), samples=True).data


def _data_then_spool_selects(dc, spool):
    """One patch of a spool, its data, then 100 windows of it, each `.data`."""
    patch = spool[200]
    patch.data
    return [patch.select(time=(i, i + 10), samples=True).data for i in range(100)]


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
        "select on 1e6 unordered floats",
        call=lambda dc, coord: coord.select((0.2, 0.4)),
        setup=_unordered,
    ),
    Row(
        "get_coord(snap=True) on 1e6 jittered labels",
        call=lambda dc, data: dc.core.get_coord(data=data, snap=True),
        setup=_jittered,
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
    *(
        Row(
            f"lazy array from a dascore recipe, {case}",
            _built,
            lambda dc, setup=setup: (_lazy_class(dc), setup(dc)),
        )
        for case, setup in _RECIPES.items()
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
        earlier=40.9e-3,
    ),
    Row(
        "q20k select station+hour",
        call=_station_hour,
        setup=_q20k_spool,
        earlier=7.75e-3,
    ),
    Row("q20k spool[i]", call=lambda dc, spool: spool[10_000], setup=_q20k_spool),
    Row("q20k union", call=_union, setup=_q20k_spool, earlier=80e-3),
    Row("q20k cut by windows", call=_cut_windows, setup=_q20k_spool),
    Row("q20k cut by annotations", call=_cut_annotations, setup=_q20k_spool),
    Row("q20k iterate enriched", call=_iterated, setup=_q20k_enriched),
    Row(
        "q20k select by an inventory attr",
        call=lambda dc, spool: spool.select(gauge_length=10.0).get_contents(),
        setup=_q20k_zoned,
    ),
    Row(
        "q20k select zone along the fiber",
        call=lambda dc, spool: spool.select(zone="north").get_contents(),
        setup=_q20k_zoned,
    ),
    Row(
        "q20k expand_by zone",
        call=lambda dc, spool: spool.expand_by("zone").get_contents(),
        setup=_q20k_zoned,
    ),
    Row(
        "q20k chunk_plan 10 min",
        call=lambda dc, spool: spool.chunk_plan(time=600),
        setup=_q20k_spool,
    ),
    Row(
        "chunk50k chunk all 10 min",
        call=lambda dc, spool: spool.chunk(time=600).get_contents(),
        setup=_chunk50k,
        earlier=397e-3,
    ),
    Row(
        "chunk50k chunk time=None",
        call=lambda dc, spool: spool.chunk(time=None).get_contents(),
        setup=_chunk50k,
        earlier=270e-3,
    ),
    Row(
        "chunk50k get_gaps",
        call=lambda dc, spool: spool.get_gaps(),
        setup=_chunk50k,
        earlier=75e-3,
    ),
    Row(
        "chunk50k get_coverage",
        call=lambda dc, spool: spool.get_coverage(),
        setup=_chunk50k,
        earlier=81e-3,
    ),
    Row(
        "memory 5k spool and get_contents",
        call=lambda dc, patches: dc.spool(patches).get_contents(),
        setup=spools.memory_patches,
        earlier=132e-3,
    ),
    Row("memory 5k select", call=_memory_select, setup=_memory_spool, earlier=9e-3),
    Row(
        "memory 5k chunk",
        call=lambda dc, spool: spool.chunk(time=600).get_contents(),
        setup=_memory_spool,
        earlier=85e-3,
    ),
    Row("1,440 windows of a 2e7-sample record", call=_record_windows, setup=_record),
    _update_row("noop", "no change", 22.9e-3),
    _update_row("small", "a small change", 293e-3),
    _update_row("rename", "a folder renamed", 204e-3),
    Row(
        "walk 200k: no-op update",
        call=_update,
        setup=lambda dc: spools.walk200k()[dc.__name__],
        earlier=143e-3,
    ),
    _fresh_index("dir 3k fresh scan", spools.dir3k, earlier=1.35),
    *_reader_rows(
        "DASDAE",
        formats.dasdae,
        formats.DASDAE_COUNT,
        earlier=(None, 312e-6, 1.31e-3),
    ),
    Row(
        "DASDAE 400-file merged read",
        call=lambda dc, spool: [x.data for x in spool.chunk(time=None)],
        setup=_indexed(formats.dasdae),
        earlier=312e-3,
    ),
    Row(
        "DASDAE spool[i].select(...).data",
        call=_selected_data,
        setup=_indexed(formats.dasdae),
    ),
    Row(
        "DASDAE spool[i].data then 100 selects",
        call=_data_then_spool_selects,
        setup=_indexed(formats.dasdae),
    ),
    *(
        row
        for name, files in formats.REGISTRY.items()
        for row in _reader_rows(
            name,
            _registry(name),
            len(files),
            unread=len(formats.UNREADABLE.intersection(files)),
        )
    ),
    *_reader_rows("SAC", formats.sac, formats.SAC_COUNT),
    _fresh_index("mixed-format directory fresh index", formats.mixed),
    _fresh_index("DASDAE directory fresh index", formats.dasdae),
    _fresh_index("PRODML directory fresh index", _registry("PRODML")),
    _fresh_index("PRODML chunked time fresh index", formats.prodml_chunked),
)
