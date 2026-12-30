"""
Seeded spool cases, and chains of spool operations on them.

A case is a few stations' patches: dims from (distance, time, channel),
time held as datetimes of two units, durations, float seconds or integers,
steps exact and fractional or no step at all, a station now and then
without time beside the others, distance ascending or descending in metres,
feet or no units, distance or time now and then in two runs a hole apart
(the later on the earlier's grid or half a step off it), a coordinate
riding time, data of three dtypes, and attrs with tags,
missing values and one name holding a number in some patches and text in
others.
It is materialized as a memory spool, or as DASDAE files dascore writes
and indexes, each run reading its own copy. A chain runs 1-6 spool
operations on it: selections of every attr form, coordinate ranges
absolute, relative and in samples, unselect, sort, indexing, chunk with
each of its options (along distance too, so a re-plan meets metres
beside feet), re-chunks of re-chunks along distance or time, then
joined, selections of the rider, concatenate, union with a second
generated spool, the gap and coverage reports and map. An update
chain edits a directory's files between operations (adds, rewrites,
touches, deletes, renames, folder moves and files no reader reads) and
updates the root spool after each edit, fully, scoped to the folder
edited, or retrying unread files.
"""

import os
import re
import shutil
from pathlib import Path

import dascore
import numpy as np
import pandas as pd
from dascore.extensions import GapTolerance
from dascore.units import get_quantity

import dasrust

TIMES = ["datetime64[ns]", "datetime64[us]", "timedelta64[ns]", "float", "int"]
# a step of 0 draws irregular labels
STEPS = {
    "datetime64[ns]": [np.timedelta64(1, "ms"), np.timedelta64(976562, "ns"), 0],
    "datetime64[us]": [np.timedelta64(1000, "us"), np.timedelta64(250, "us")],
    "timedelta64[ns]": [np.timedelta64(1, "ms"), np.timedelta64(10, "ms"), 0],
    "float": [0.1, 1 / 3, 0.25, 0],
    "int": [3, 1],
}
START = np.datetime64("2024-01-02T00:00:00", "ns")


def _pick(rng, options):
    return options[int(rng.integers(len(options)))]


def _time(rng, family, start, count):
    """A time coordinate of a family: an exact grid, or irregular labels."""
    step = _pick(rng, STEPS[family])
    irregular = family != "int" and isinstance(step, int)
    offsets = np.cumsum(rng.integers(1, 5, count)) if irregular else None
    if family.startswith("datetime"):
        unit = family[len("datetime64[") : -1]
        if irregular:
            offsets = offsets * np.timedelta64(1, "ms")
            return (START + offsets + start * np.timedelta64(1, "s")).astype(family)
        begin = (START + start * np.timedelta64(1, "s")).astype(family)
        return begin + np.arange(count) * step.astype(f"m8[{unit}]")
    if irregular and family.startswith("timedelta"):
        return start * np.timedelta64(1, "s") + offsets * np.timedelta64(1, "ms")
    if irregular:
        return start + offsets * 0.1
    if family.startswith("timedelta"):
        return start * np.timedelta64(1, "s") + np.arange(count) * step
    if family == "float":
        return start + np.arange(count) * step
    return start * 10 + np.arange(count) * step


def _patch_spec(rng, station, index, family, dims):
    """One patch of a station, its start after the one before."""
    counts = {"time": int(rng.integers(3, 9)), "distance": int(rng.integers(2, 5))}
    counts["channel"] = int(rng.integers(1, 3))
    start = index * 2 + int(rng.integers(0, 2))
    attrs = {"station": f"S{station}", "tag": _pick(rng, ["a", "b", "", "ab1"])}
    if rng.random() < 0.5:
        attrs["data_type"] = _pick(rng, ["velocity", "strain_rate", ""])
    if rng.random() < 0.4:
        attrs["code"] = _pick(rng, [1, 2.5, "x", "y1"])
    if rng.random() < 0.3:
        attrs["gain"] = float(_pick(rng, [1.0, 2.0, 10.0]))
    return {
        "dims": dims,
        "counts": counts,
        "time": (family, start, int(rng.integers(1 << 30))),
        "distance": (
            _pick(rng, [1.0, -1.0, 0.5]),
            _pick(rng, ["m", "ft", None]),
            float(_pick(rng, [0.0, 10.0])),
        ),
        "dtype": _pick(rng, ["f4", "f8", "i2"]),
        "attrs": attrs,
    }


def spool_case(seed: int | dict) -> dict:
    """A seeded spool case."""
    if isinstance(seed, dict):  # a test's own case
        return seed
    rng = np.random.default_rng(seed)
    stations = int(rng.integers(1, 4))
    dims = _pick(rng, [("distance", "time"), ("time", "distance"), ("time",)])
    if rng.random() < 0.2:
        dims = (*dims, "channel")
    mixed = rng.random() < 0.15
    patches = []
    for station in range(stations):
        family = _pick(rng, TIMES) if mixed or station == 0 else patches[0]["time"][0]
        held = dims
        if mixed and station and rng.random() < 0.3:
            held = tuple(d for d in dims if d != "time") or ("distance",)
        for index in range(int(rng.integers(1, 6))):
            patches.append(_patch_spec(rng, station, index, family, held))
    where = "directory" if rng.random() < 0.3 else "memory"
    # runs and riders draw apart, so the cases above stay as they were
    apart = np.random.default_rng([seed, 3])
    for spec in patches:
        spec["runs"] = _pick(apart, [None, None, None, "distance", "time"])
        spec["rider"] = bool(apart.random() < 0.2)
    # so does where a later run starts: on the earlier one's grid, or off it
    off = np.random.default_rng([seed, 6])
    for spec in patches:
        spec["hole"] = _pick(off, [2.0, 2.5])
    return {"patches": patches, "where": where}


def build_patch(dc, spec):
    """One patch of a spec, built with dc."""
    rng = np.random.default_rng(spec["time"][2])
    counts = spec["counts"]
    family, start, _ = spec["time"]
    coords = {}
    if "time" in spec["dims"]:
        coords["time"] = _time(rng, family, start, counts["time"])
        if spec.get("rider"):
            coords["label"] = ("time", np.arange(counts["time"]) * 2.0 + start)
    if "distance" in spec["dims"]:
        step, units, origin = spec["distance"]
        values = origin + np.arange(counts["distance"]) * step
        coords["distance"] = values
    if "channel" in spec["dims"]:
        coords["channel"] = np.arange(counts["channel"])
    if (name := spec.get("runs")) in coords:
        coords[name] = _two_runs(dc, coords[name], spec.get("hole", 2.0))
    shape = tuple(counts[d] for d in spec["dims"])
    data = (np.arange(np.prod(shape)).reshape(shape) % 7).astype(spec["dtype"])
    patch = dc.Patch(data=data, coords=coords, dims=spec["dims"], attrs=spec["attrs"])
    units = spec["distance"][1]
    if "distance" in spec["dims"] and units is not None:
        patch = patch.set_units(distance=units)
    return patch


def _two_runs(dc, values, hole=2.0):
    """An even grid as two runs, the second a hole of `hole` steps on (two
    for integers); other labels as they are.
    """
    if not _holed(values):
        return values
    steps = np.diff(values)
    half = len(values) // 2
    joined = dascore.core.coords.concat_coords if dc is dascore else dc.concat_coords
    hole = hole if values.dtype.kind != "i" else 2
    parts = (values[:half], values[half:] + hole * steps[0])
    return joined(*[dc.get_coord(data=x) for x in parts])


def _holed(values) -> bool:
    """Whether `_two_runs` splits these labels: an even grid of four or more."""
    steps = np.diff(values)
    return len(values) >= 4 and bool((steps == steps[0]).all())


def materialize(case, root: Path) -> Path:
    """The case's DASDAE files, independently indexed by both libraries once."""
    source = root / "pristine"
    if not (source / ".dascore_index.sqlite3").exists():
        shutil.rmtree(source, ignore_errors=True)
        source.mkdir(parents=True)
        for i, spec in enumerate(case["patches"]):
            folder = source / f"station={spec['attrs']['station']}"
            folder.mkdir(exist_ok=True)
            dascore.write(build_patch(dascore, spec), folder / f"p{i}.h5", "DASDAE")
        dascore.spool(source).update(progress=None)
    if not (source / ".dasrust_index.sqlite3").exists():
        dasrust.spool(source).update(progress=None)
    return source


def working_copy(case, root: Path, name: str) -> Path:
    """A copy of the case's indexed directory for one run to read and edit."""
    source = materialize(case, root)
    count = 0
    while (root / f"{name}{count}").exists():
        count += 1
    return Path(shutil.copytree(source, root / f"{name}{count}"))


def build_spool(dc, case, root: Path | None):
    """The case's spool in dc: of patches in memory, or of its directory."""
    if case["where"] == "memory":
        return dc.spool([build_patch(dc, spec) for spec in case["patches"]])
    return dc.spool(working_copy(case, root, dc.__name__))


# --- the operations -------------------------------------------------------


def _bounds(rng, values):
    """A range over some values: open, inside, or outside them."""
    values = sorted(values)
    lo, hi = values[0], values[-1]
    pick = rng.integers(6)
    if pick == 0:
        return (None, hi)
    if pick == 1:
        return (lo, None)
    if pick == 2:
        mid = values[len(values) // 2]
        return (lo, mid)
    if pick == 3:
        return (values[len(values) // 3], values[-1 - len(values) // 3])
    if pick == 4:
        return (hi, hi)
    return (lo, hi)


def _times(case):
    """The time labels a case's patches hold, and their family."""
    rng_values = []
    for spec in case["patches"]:
        if "time" not in spec["dims"]:
            continue
        rng = np.random.default_rng(spec["time"][2])
        values = _time(rng, spec["time"][0], spec["time"][1], spec["counts"]["time"])
        rng_values.append((spec["time"][0], values))
    return rng_values


def s_select_attr(rng, case):
    """An attr selection, of any form."""
    stations = sorted({p["attrs"]["station"] for p in case["patches"]})
    forms = [
        {"station": _pick(rng, stations)},
        {"station": "S*"},
        {"station": list(stations[: int(rng.integers(1, len(stations) + 1))])},
        {"tag": _pick(rng, ["a", "b", "", "a*", "?b*", "[ab]*"])},
        {"tag": ("a", "b")},
        {"code": _pick(rng, [1, 2.5, "x", (1, 3), [1, "x"]])},
        {"gain": _pick(rng, [(1.0, 5.0), 2.0, (None, 1.0)])},
        {"data_type": _pick(rng, ["velocity", "", "strain*"])},
        {"source_path": "*/p1*" if case["where"] == "directory" else "memory*"},
        {"station": __import__("re").compile("S[01]")},
        {"nothing_here": 1},
    ]
    return ("select", _pick(rng, forms), {})


def s_select_time(rng, case):
    """An absolute range on time, in the family of a patch's time."""
    family, values = _pick(rng, _times(case))
    lo, hi = _bounds(rng, list(values))
    if family.startswith("datetime") and rng.random() < 0.3:
        lo = None if lo is None else str(np.datetime64(lo, "ns"))
    return ("select", {"time": (lo, hi)}, {})


def s_select_distance(rng, case):
    """An absolute range on distance, sometimes as a quantity."""
    spec = _pick(rng, case["patches"])
    if "distance" not in spec["dims"]:
        return ("select", {"distance": (0, 1)}, {})
    step, _, origin = spec["distance"]
    values = origin + np.arange(spec["counts"]["distance"]) * step
    lo, hi = _bounds(rng, list(values))
    if rng.random() < 0.3:
        unit = get_quantity("m")
        lo = None if lo is None else lo * unit
        hi = None if hi is None else hi * unit
    return ("select", {"distance": (lo, hi)}, {})


def s_select_samples(rng, case):
    """A sample range on time."""
    lo = _pick(rng, [None, 0, 1, 2, -2])
    hi = _pick(rng, [None, 2, 4, -1])
    return ("select", {"time": (lo, hi)}, {"samples": True})


def s_select_relative(rng, case):
    """
    A relative range on time, in the family every patch's time is of, or
    in seconds where they hold several.
    """
    families = {p["time"][0] for p in case["patches"]}
    family = families.pop() if len(families) == 1 else "mixed"
    if family == "mixed":
        bounds = _pick(rng, [(0.001, 0.004), (None, 0.002), (-0.003, None)])
    elif family in ("float",):
        bounds = _pick(rng, [(0.1, 0.5), (None, 0.3), (-0.3, None)])
    elif family == "int":
        bounds = _pick(rng, [(3, 9), (None, 6)])
    else:
        ms = np.timedelta64(1, "ms")
        bounds = _pick(rng, [(ms, 4 * ms), (None, 2 * ms), (-3 * ms, None)])
    return ("select", {"time": bounds}, {"relative": True})


def s_select_rider(rng, case):
    """A range on the coordinate riding time."""
    bounds = _pick(rng, [(None, 6.0), (3.0, None), (2.5, 10.5), (4.0, 4.0)])
    return ("select", {"label": bounds}, {})


def s_chunk_distance(rng, case):
    """Chunk along distance by a length, so a re-plan meets metres beside feet."""
    length = _pick(rng, [1.5, 2.0, get_quantity("3 ft")])
    options = {"keep_partial": True, "on_missing_dim": "drop"}
    return ("chunk", {"distance": length}, options)


def s_rechunk(rng, case):
    """
    Chunk along distance or time, again by another length, then join: a
    re-chunk of a re-chunk over metres beside feet, or across runs.
    """
    dim = _pick(rng, ["distance", "time"])
    if dim == "distance":
        sizes = [0.5, 1.5, 2.0, 1.0, get_quantity("3 ft")]
        lengths = [_pick(rng, sizes) for _ in range(2)]
    else:
        lengths = [_length(rng, case) for _ in range(2)]
    options = {"keep_partial": True, "on_missing_dim": "drop"}
    steps = [("chunk", {dim: x}, options) for x in lengths]
    return [*steps, ("chunk", {dim: None}, {"on_missing_dim": "drop"})]


def s_unselect(rng, case):
    """An attr selection's complement."""
    stations = sorted({p["attrs"]["station"] for p in case["patches"]})
    return ("unselect", _pick(rng, [{"station": stations[0]}, {"tag": "a*"}]), {})


def s_sort(rng, case):
    """A sort by a coordinate or an attr."""
    return ("sort", _pick(rng, ["time", "station", "distance", "tag", "code", "x"]), {})


def s_index(rng, case):
    """Indexing by int, slice, mask, int array or Series."""
    return ("index", _pick(rng, ["int", "neg", "slice", "mask", "ints", "series"]), {})


def _family(case):
    """The time family of the case's first patch."""
    return case["patches"][0]["time"][0]


def _length(rng, case):
    """A chunk length in what the case's time is counted in."""
    family = _family(case)
    if family.startswith(("datetime", "timedelta")):
        ms = np.timedelta64(1, "ms")
        return _pick(rng, [3 * ms, 0.002, ms, get_quantity("2 ms")])
    if family == "float":
        return _pick(rng, [0.3, 0.25, 1.0, get_quantity("0.5 s")])
    return _pick(rng, [5, 9, 3])


def _overlap(length):
    """An overlap a third of a length, of its kind."""
    if isinstance(length, np.timedelta64):
        return length // 3
    if isinstance(length, float):
        return length / 3
    return max(length // 3, 1)


def _tolerance(rng, case):
    """A tolerance of any form the case's time takes."""
    width = np.timedelta64(5, "ms") if _family(case)[0] in "dt" else 0.5
    return _pick(rng, [1.5, 3, width, GapTolerance.samples(2), get_quantity("4 ms")])


def s_chunk(rng, case):
    """Chunk along time (now and then distance), with its options."""
    if rng.random() < 0.1:
        return ("chunk", {"distance": None, "on_missing_dim": "drop"}, {})
    value = _pick(rng, [_length(rng, case), None, None, get_quantity("200 B")])
    kwargs = {}
    plain = value is not None and not hasattr(value, "units")
    if plain and rng.random() < 0.3:
        kwargs["overlap"] = _overlap(value)
    if value is not None and rng.random() < 0.3:
        kwargs["keep_partial"] = True
    if rng.random() < 0.3:
        kwargs["tolerance"] = _tolerance(rng, case)
    if rng.random() < 0.2:
        kwargs["max_shift"] = 0.4
    if rng.random() < 0.5:
        kwargs["conflict"] = _pick(rng, ["drop", "keep_first", "raise"])
    if rng.random() < 0.15:
        kwargs["group"] = "tag"
    if rng.random() < 0.3:
        kwargs["on_missing_dim"] = "drop"
    return ("chunk", {"time": value}, kwargs)


def s_concatenate(rng, case):
    """Concatenate along time, by a count or whole, or along a new dim."""
    form = _pick(rng, [{"time": None}, {"time": 2}, {"rank": None}, {"time": 1}])
    kwargs = {"conflict": _pick(rng, ["drop", "keep_first", "raise"])}
    return ("concatenate", form, kwargs)


def s_union(rng, case):
    """A union with a second generated spool."""
    return ("union", int(rng.integers(1 << 30)), {})


def s_report(rng, case):
    """A gap or coverage report, its options drawn as chunk's."""
    kwargs = {}
    if rng.random() < 0.3:
        kwargs["tolerance"] = _tolerance(rng, case)
    if rng.random() < 0.2:
        kwargs["group"] = "tag"
    return (_pick(rng, ["gaps", "coverage"]), _pick(rng, ["time", "distance"]), kwargs)


def s_map(rng, case):
    """Map np.sum over the patches."""
    return ("map", None, {})


def s_backend(rng, case):
    """Set the spool's backend, or unset it."""
    return ("backend", _pick(rng, ["numpy", "lazy", None]), {})


def s_snap(rng, case):
    """Snap each patch's coordinates as it loads."""
    names = _pick(rng, [(), ("time",), ("distance",)])
    kwargs = _pick(rng, [{}, {"reverse": True}, {"max_shift": 0.4}])
    return ("snap", names, kwargs)


def s_fill(rng, case):
    """Fill gaps along time (now and then distance), every one or up to a size."""
    if rng.random() < 0.1:
        return ("fill", ("distance",), {})
    form = _pick(rng, [(("time",), {}), ((), {"time": _length(rng, case)})])
    args, kwargs = form
    if rng.random() < 0.2:
        args, kwargs = (), {"time": int(rng.integers(0, 6)), "samples": True}
    if rng.random() < 0.3:
        kwargs["fill_value"] = _pick(rng, [0, -1.5, None])
    if rng.random() < 0.3:
        kwargs["conflict"] = _pick(rng, ["drop", "keep_first", "raise"])
    return ("fill", args, kwargs)


def s_windows(rng, case):
    """Explicit windows on time or distance, or boxes on both."""
    names = _pick(rng, [["time"], ["distance"], ["time", "distance"]])
    count = int(rng.integers(1, 4))
    out = {}
    for name in names:
        rows = []
        for _ in range(count):
            spec = _pick(rng, case["patches"])
            if name not in spec["dims"] or (name == "time" and not _times(case)):
                rows.append((None, None))
                continue
            if name == "time":
                _, values = _pick(rng, _times(case))
            else:
                step, _, origin = spec["distance"]
                values = origin + np.arange(spec["counts"]["distance"]) * step
            rows.append(_bounds(rng, list(values)))
        out[name] = np.array(rows, dtype=object)
    return ("select", out, {})


OPERATIONS = [
    (s_select_attr, 4),
    (s_select_time, 4),
    (s_select_distance, 2),
    (s_select_samples, 1),
    (s_select_relative, 1),
    (s_unselect, 1),
    (s_sort, 2),
    (s_index, 3),
    (s_chunk, 4),
    (s_concatenate, 2),
    (s_union, 1),
    (s_report, 2),
    (s_map, 1),
]


def spool_chain(seed: int):
    """A case and 1-6 operations on it, drawn from the seed."""
    case = spool_case(seed)
    rng = np.random.default_rng([seed, 1])
    ops, weights = zip(*OPERATIONS, strict=True)
    p = np.asarray(weights, float) / sum(weights)
    count = rng.integers(1, 7)
    steps = [ops[rng.choice(len(ops), p=p)](rng, case) for _ in range(count)]
    # the rider and distance steps draw apart, so the chains above stay
    apart = np.random.default_rng([seed, 4])
    for k in range(len(steps)):
        if apart.random() < 0.15:
            steps[k] = _pick(apart, [s_select_rider, s_chunk_distance])(apart, case)
    # so do re-chunks of re-chunks, of patches in memory: a directory's
    # members merge from the index in dascore, without their history and
    # with numpy's steps, which dasrust does not follow yet
    again = np.random.default_rng([seed, 5])
    if again.random() < 0.2 and case["where"] == "memory":
        at = int(again.integers(len(steps) + 1))
        steps[at:at] = s_rechunk(again, case)
    # and the steps of the verbs added since
    later = np.random.default_rng([seed, 6])
    for verb in (s_backend, s_snap):
        if later.random() < 0.15:
            steps.insert(int(later.integers(len(steps) + 1)), verb(later, case))
    last = np.random.default_rng([seed, 7])
    for verb in (s_fill,):
        if last.random() < 0.15:
            steps.insert(int(last.integers(len(steps) + 1)), verb(last, case))
    windows = np.random.default_rng([seed, 8])
    if windows.random() < 0.15:
        steps.insert(int(windows.integers(len(steps) + 1)), s_windows(windows, case))
    return case, steps


def _index(spool, how, rng):
    """Index a spool the way a step says, from its contents."""
    n = len(spool.get_contents())
    if how == "int":
        return spool[int(rng.integers(max(n, 1)))]
    if how == "neg":
        return spool[-1]
    if how == "slice":
        return spool[1:]
    if how == "mask":
        return spool[np.arange(n) % 2 == 0]
    if how == "ints":
        picked = np.array([0, 0, -1][: max(n, 1)]) if n else np.array([], int)
        return spool[picked]
    contents = spool.get_contents()
    return spool[contents["station"] == contents["station"].iloc[0]] if n else spool


# a working copy's folder, which differs between the two libraries' runs
_COPY = re.compile(r"/(dascore|dasrust)\d+/")


def _seen(spool, unlike=()):
    """
    What a spool shows: its length, contents and patches, read in the chain.
    Absolute paths (a union's) name each library's own copy, made one. The
    contents leave out the columns `unlike`, in which the libraries differ.
    """
    if isinstance(spool, dascore.Patch):
        return spool
    contents = spool.get_contents()
    if "source_path" in contents:
        paths = contents["source_path"]
        contents["source_path"] = paths.map(
            lambda x: _COPY.sub("/<copy>/", x) if isinstance(x, str) else x
        )
    return len(spool), contents.drop(columns=list(unlike), errors="ignore"), list(spool)


def _other(dc, seed, root):
    """The second spool a union step joins: a generated case of its own."""
    case = spool_case(seed)
    return build_spool(dc, case, None if root is None else root / f"other{seed}")


def _held(case, done):
    """The patch specs the spool may hold, a union's among them, each with
    where its case keeps them.
    """
    cases = [case] + [spool_case(s[1]) for s in done if s[0] == "union"]
    return [(p, c["where"]) for c in cases for p in c["patches"]]


def _step(dc, spool, step, rng, root):
    """One chain step: the spool it leaves, and any report it makes."""
    name, args, kwargs = step
    if name == "select":
        return spool.select(**args, **kwargs), None
    if name == "unselect":
        return spool.unselect(**args), None
    if name == "sort":
        return spool.sort(args), None
    if name == "chunk":
        return spool.chunk(**args, **kwargs), None
    if name == "concatenate":
        return spool.concatenate(**args, **kwargs), None
    if name == "union":
        return spool + _other(dc, args, root), None
    if name == "gaps":
        return spool, spool.get_gaps(args, **kwargs)
    if name == "coverage":
        return spool, spool.get_coverage(args, **kwargs)
    if name == "map":
        return spool, spool.map(np.sum, progress=None)
    if name == "backend":
        return spool.set_backend(args), None
    if name == "snap":
        return spool.snap_coords(*args, **kwargs), None
    if name == "fill":
        return spool.fill_gaps(*args, **kwargs), None
    return _index(spool, args, rng), None


def _plan_accident(case, done, step) -> bool:
    """
    Whether a step meets a plan difference dasrust keeps (docs/deviations.md):
    a re-plan along durations of a plan stating its units (a concatenation,
    or a chunk by a quantity), whose member windows dascore selects as
    quantities.
    """

    def stating(s) -> bool:
        lengths = s[1].values() if isinstance(s[1], dict) else ()
        return s[0] == "concatenate" or any(hasattr(x, "units") for x in lengths)

    if _along(step) != "time" or not any(
        _along(s) == "time" and stating(s) for s in done
    ):
        return False
    held = [p for p, _ in _held(case, done) if "time" in p["dims"]]
    return any(p["time"][0] == "timedelta64[ns]" for p in held)


def _gapped(patch) -> bool:
    """Whether a patch has times in floating point without a step."""
    if "time" not in patch.dims:
        return False
    coord = patch.get_coord("time")
    return coord.step is None and np.dtype(coord.dtype).kind == "f" and len(coord) > 2


def _window(step):
    """
    The length and overlap in time of a chunk's windows, None where it
    merges or takes a duration or a size of data.
    """
    if step[0] != "chunk":
        return None
    size, over = step[1].get("time"), step[2].get("overlap") or 0
    if getattr(size, "units", None) == "second":
        size = size.magnitude
    numbers = all(isinstance(x, int | float) for x in (size, over))
    return (size, over) if numbers else None


def _gap_accident(step, spool) -> bool:
    """
    Whether a step cuts windows over a gap in times of floating point, whose
    edges dascore adds up (docs/deviations.md).
    """
    return _window(step) is not None and any(_gapped(patch) for patch in spool)


def _assert_windows(dc, spool, step):
    """
    Windows of each patch with a gap in its times are no longer than asked
    and lose no sample; without overlap none is in two.
    """
    size, over = _window(step)
    for patch in spool:
        if not _gapped(patch):
            continue
        labels = np.sort(patch.get_array("time"))
        for overlap in {None, over or None}:
            plan = dc.spool(patch).chunk(time=size, overlap=overlap, keep_partial=True)
            # a label can load with other last digits
            held = [np.round(p.get_array("time"), 9) for p in plan]
            assert all(np.ptp(x) < size for x in held)
            found = np.concatenate(held)
            found = np.sort(found) if overlap is None else np.unique(found)
            assert found.tolist() == np.round(labels, 9).tolist()


def _along(step) -> str | None:
    """
    The dimension a planning step (chunk, concatenate, fill, explicit
    windows) plans along.
    """
    name, args, kwargs = step
    windowed = name == "select" and any(
        isinstance(x, np.ndarray) for x in args.values()
    )
    if name in ("chunk", "concatenate") or windowed:
        return next(iter(args))
    if name == "fill":
        return args[0] if args else next(x for x in kwargs if x in ("time", "distance"))
    return None


def _lazy_accident(done, step) -> bool:
    """
    Whether a step computes on patches of the lazy backend, which dasrust
    reads where dascore's stay lazy or refuse (docs/deviations.md): a map,
    or any step once a plan's members are joined as they are handed out.
    """
    seen = [*done, step]
    backends = [s[1] for s in seen if s[0] == "backend"]
    planned = any(_along(s) is not None for s in seen)
    return bool(backends) and backends[-1] == "lazy" and (planned or step[0] == "map")


def _kinds(case, done) -> set[str]:
    """The kinds of times a spool holds."""
    kind = lambda family: family[:8] if "64" in family else "number"  # noqa
    return {kind(p["time"][0]) for p, _ in _held(case, done)}


def _joined_accident(case, done, step, spool) -> bool:
    """
    Whether a step joins times of several kinds after a range, which dascore
    refuses where none has a step (docs/deviations.md).
    """
    ranged = any(s[0] == "select" and isinstance(s[1].get("time"), tuple) for s in done)
    if step[0] != "concatenate" or not ranged or len(_kinds(case, done)) < 2:
        return False
    return bool(spool.get_contents()["time_step"].isna().all())


def _windows_accident(case, ran, step) -> bool:
    """
    Whether a step meets explicit windows' pieces where dasrust differs
    (docs/deviations.md), `ran` being the steps run so far: a view of them,
    which dascore plans anew under a plan id of its own, until a later plan
    replaces them; or a plan or report over them, or over a plan of them,
    along a coordinate with holes or no step, or a chunk by data size, which
    dascore makes without their rows' runs and sizes. The chains window no
    rider.
    """
    planned = [s for s in ran if _along(s) is not None]
    if not any(s[0] == "select" for s in planned):
        return False
    pieces = planned[-1][0] == "select"
    name, args, _ = step
    if name in ("select", "unselect", "sort") and _along(step) is None:
        return pieces
    if name == "index":
        return pieces and args not in ("int", "neg")  # a position, not a patch
    dim = args if name in ("gaps", "coverage") else _along(step)
    sized = name == "chunk" and any(
        hasattr(x, "units") and x.is_compatible_with("byte") for x in args.values()
    )
    return dim is not None and (sized or _unstepped(case, ran, dim))


def _unstepped(case, ran, dim) -> bool:
    """
    Whether a patch the spool may hold has holes along dim, or, in a
    directory, no step there (whose labels dascore's planning reads, warning).
    """
    for spec, where in _held(case, ran):
        labels = _labels(spec, dim)
        if labels is None:
            continue
        if spec.get("runs") == dim and _holed(labels):
            return True
        gaps = np.diff(labels).astype(float)
        uneven = len(gaps) and not np.allclose(gaps, gaps[0], rtol=1e-9, atol=0)
        if where == "directory" and uneven:
            return True
    return False


def _labels(spec, dim):
    """The labels a spec's patch holds along dim before any hole; None if none."""
    if dim not in spec["dims"]:
        return None
    if dim == "time":
        rng = np.random.default_rng(spec["time"][2])
        return _time(rng, *spec["time"][:2], spec["counts"]["time"])
    if dim == "distance":
        step, _, origin = spec["distance"]
        return origin + np.arange(spec["counts"]["distance"]) * step
    return np.arange(spec["counts"][dim])


# Columns of the contents that dasrust states as the patches hold them, after
# a range or a fill of concatenated numbers, where dascore states the range's
# bounds or nothing (docs/deviations.md): by seed, each with the result from
# which on it differs.
_RIDER = ("label_min", "label_max", "label_step")
STATED_AS_LOADED = {
    # the size of a filled concatenation
    138: {"data_size": 2},
    # the range's end; the ends of the coordinate riding along; and the path
    # of the plan dascore makes anew to find those, once they are selected by
    535: {"time_max": 3, **dict.fromkeys(_RIDER, 3), "source_path": 5},
    # the rider's ends; and those of a patch left without samples
    1527: dict.fromkeys(_RIDER, 4)
    | dict.fromkeys(("time_min", "time_max", "time_step"), 6),
}


def run_spool_chain(dc, case, steps, root=None, unlike=None):
    """
    Build the case's spool with dc and run the chain; every step's result.
    The columns `unlike` (STATED_AS_LOADED) are left out from where they
    differ, and dasrust's are held against its patches there.
    """
    unlike = unlike or {}

    def unlike_at(result):
        return [name for name, at in unlike.items() if at <= result]

    spool = build_spool(dc, case, root)
    out = [_seen(spool)]
    rng = np.random.default_rng(len(steps))
    ran = []
    for k, step in enumerate(steps):
        done = steps[:k]
        if (
            _plan_accident(case, done, step)
            or _lazy_accident(done, step)
            or _joined_accident(case, done, step, spool)
            or _windows_accident(case, ran, step)
        ):
            out.append(_seen(spool, unlike_at(k + 1)))
            continue
        if _gap_accident(step, spool):
            _step(dc, spool, step, rng, root)  # what it refuses, both refuse
            if dc is not dascore:
                _assert_windows(dc, spool, step)
            # the patches without a gap are cut as in dascore
            stepped = np.array([not _gapped(patch) for patch in spool])
            if not stepped.any():
                out.append(_seen(spool, unlike_at(k + 1)))
                continue
            spool = spool[stepped]
        after, report = _step(dc, spool, step, rng, root)
        ran.append(step)
        spool = after
        out.append(_seen(spool, unlike_at(k + 1)) if report is None else report)
        if isinstance(spool, dascore.Patch):
            break
        if dc is not dascore:
            _assert_states([x for x, at in unlike.items() if at == k + 1], spool)
    return out


def _assert_states(names, spool):
    """The contents' columns `names` state what the spool's patches hold."""
    contents = spool.get_contents()
    for name in names:
        if name == "source_path":  # it names a plan, no patch
            continue
        held = [_held_value(name, patch) for patch in spool]
        assert [None if pd.isna(x) else x for x in contents[name]] == held


def _held_value(name, patch):
    """What a patch holds of a contents column; None if nothing."""
    if name == "data_size":
        return patch.data.size
    coord, what = name.split("_")
    if not patch.data.size or coord not in patch.coords.coord_map:
        return None
    held = patch.get_coord(coord)
    return held.step if what == "step" else getattr(held, what)()


# --- updates after file edits ----------------------------------------------

EDITS = ("add", "rewrite", "touch", "delete", "rename", "move", "junk")


def s_update(rng, case):
    """A file edit, then an update of the root: full, scoped or retrying."""
    how = _pick(rng, ["full", "full", "scoped", "retry"])
    return (
        "update",
        _pick(rng, EDITS),
        {"how": how, "seed": int(rng.integers(1 << 30))},
    )


UPDATE_OPERATIONS = [
    (s_update, 5),
    (s_select_attr, 2),
    (s_select_time, 2),
    (s_sort, 1),
    (s_index, 1),
]


def update_chain(seed: int):
    """A directory case and 2-8 operations, edits and updates among them."""
    case = {**spool_case(seed), "where": "directory"}
    rng = np.random.default_rng([seed, 2])
    ops, weights = zip(*UPDATE_OPERATIONS, strict=True)
    p = np.asarray(weights, float) / sum(weights)
    steps = [
        ops[rng.choice(len(ops), p=p)](rng, case) for _ in range(rng.integers(2, 9))
    ]
    return case, steps


def _new_spec(rng, case, seed):
    """A patch of one of the case's stations, after every other."""
    spec = _pick(rng, case["patches"])
    family, start, _ = spec["time"]
    return {**spec, "time": (family, start + 50 + int(rng.integers(20)), seed)}


def edit(path: Path, how: str, seed: int, case) -> str:
    """Edit a run's directory as a step says; the folder edited, relative."""
    rng = np.random.default_rng(seed)
    files = sorted(x for x in path.rglob("*.h5") if x.is_file())
    folders = sorted(x for x in path.iterdir() if x.is_dir() and x.name[0] != ".")
    if how == "add" or not files:
        spec = _new_spec(rng, case, seed)
        folder = path / f"station={spec['attrs']['station']}"
        folder.mkdir(exist_ok=True)
        dascore.write(build_patch(dascore, spec), folder / f"n{seed}.h5", "DASDAE")
        return folder.name
    target = files[int(rng.integers(len(files)))]
    if how == "rewrite":
        target.unlink()
        dascore.write(
            build_patch(dascore, _new_spec(rng, case, seed)), target, "DASDAE"
        )
    elif how == "touch":
        stat = target.stat()
        os.utime(target, ns=(stat.st_atime_ns, stat.st_mtime_ns + 7_000_000_000))
    elif how == "delete":
        target.unlink()
    elif how == "rename":
        target.rename(target.with_name(f"r{target.name}"))
    elif how == "junk":
        (target.parent / f"junk{seed}.txt").write_bytes(b"not fiber data")
    else:
        folder = _pick(rng, folders)
        name = _pick(rng, ["station=S7", f"{folder.name}__site=x", "plain"])
        if not (path / name).exists():
            folder.rename(path / name)
            return name
        return folder.name
    return target.parent.relative_to(path).as_posix()


def _read_now(spool):
    """What a spool shows, its patches' data read before the files change."""
    if isinstance(spool, dascore.Patch):
        return spool.load()
    patches = [p.load() for p in spool]
    return len(spool), spool.get_contents(), patches


def run_update_chain(dc, case, steps, root):
    """Build the case's directory spool with dc; run the chain, edits too."""
    path = working_copy(case, root, dc.__name__)
    base = spool = dc.spool(path)
    out = [_read_now(spool)]
    rng, ran = np.random.default_rng(len(steps)), []
    for step in steps:
        name, args, kwargs = step
        if name == "update":
            folder = edit(path, args, kwargs["seed"], case)
            if kwargs["how"] == "scoped":
                base = base.update(paths=[folder], progress=None)
            else:
                retry = kwargs["how"] == "retry"
                base = base.update(retry_unreadable=retry, progress=None)
            spool, ran = base, []
        else:
            if name == "select":
                after = spool.select(**args, **kwargs)
            elif name == "sort":
                after = spool.sort(args)
            else:
                after = _index(spool, args, rng)
            spool = after
            ran.append(step)
        out.append(_read_now(spool))
        if isinstance(spool, dascore.Patch):
            spool, ran = base, []
    return out
