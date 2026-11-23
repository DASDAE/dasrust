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
from dascore.units import get_quantity
from dascore.utils.gaps import GapTolerance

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


def spool_case(seed: int) -> dict:
    """A seeded spool case."""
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
    steps = np.diff(values)
    if len(values) < 4 or not (steps == steps[0]).all():
        return values
    half = len(values) // 2
    joined = dascore.core.coords.concat_coords if dc is dascore else dc.concat_coords
    hole = hole if values.dtype.kind != "i" else 2
    parts = (values[:half], values[half:] + hole * steps[0])
    return joined(*[dc.get_coord(data=x) for x in parts])


def materialize(case, root: Path) -> Path:
    """The case's DASDAE files, indexed by dascore, made once."""
    source = root / "pristine"
    if not (source / ".dascore_index.sqlite3").exists():
        shutil.rmtree(source, ignore_errors=True)
        source.mkdir(parents=True)
        for i, spec in enumerate(case["patches"]):
            folder = source / f"station={spec['attrs']['station']}"
            folder.mkdir(exist_ok=True)
            dascore.write(build_patch(dascore, spec), folder / f"p{i}.h5", "DASDAE")
        dascore.spool(source).update(progress=None)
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
    # with numpy's steps, which daso3 does not follow yet
    again = np.random.default_rng([seed, 5])
    if again.random() < 0.2 and case["where"] == "memory":
        at = int(again.integers(len(steps) + 1))
        steps[at:at] = s_rechunk(again, case)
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
_COPY = re.compile(r"/(dascore|daso3)\d+/")


def _seen(spool):
    """
    What a spool shows: its length, contents and patches, read in the chain.
    Absolute paths (a union's) name each library's own copy, made one.
    """
    if isinstance(spool, dascore.Patch):
        return spool
    contents = spool.get_contents()
    if "source_path" in contents:
        paths = contents["source_path"]
        contents["source_path"] = paths.map(
            lambda x: _COPY.sub("/<copy>/", x) if isinstance(x, str) else x
        )
    return len(spool), contents, list(spool)


def _other(dc, seed, root):
    """The second spool a union step joins: a generated case of its own."""
    case = spool_case(seed)
    return build_spool(dc, case, None if root is None else root / f"other{seed}")


def _unchecked(spool, done) -> bool:
    """
    Whether a plan meets dascore's check for members a selection emptied
    where it raises TypeError (docs/deviations.md): a selected coordinate
    whose rows show text ends, or no step at all.
    """
    contents = spool.get_contents()
    names = {x for s in done if s[0] == "select" for x in s[1]}
    for name in (x for x in names if f"{x}_min" in contents):
        ends, steps = contents[f"{name}_min"], contents[f"{name}_step"]
        text = any(isinstance(x, str) for x in ends)
        stepless = steps.dtype == object and len(steps) and steps.isna().all()
        if text or stepless:
            return True
    return False


def _held(case, done):
    """The patch specs the spool may hold, a union's among them, each with
    where its case keeps them.
    """
    cases = [case] + [spool_case(s[1]) for s in done if s[0] == "union"]
    return [(p, c["where"]) for c in cases for p in c["patches"]]


def _in_runs(spec) -> bool:
    """Whether a patch holds time in two runs: an even grid `_two_runs` cut."""
    if spec["runs"] != "time" or "time" not in spec["dims"]:
        return False
    rng = np.random.default_rng(spec["time"][2])
    steps = np.diff(_time(rng, *spec["time"][:2], spec["counts"]["time"]))
    return len(steps) >= 3 and bool((steps == steps[0]).all())


def _irregular(spec) -> bool:
    """Whether a patch holds time as labels with no step."""
    if "time" not in spec["dims"]:
        return False
    rng = np.random.default_rng(spec["time"][2])
    steps = np.diff(_time(rng, *spec["time"][:2], spec["counts"]["time"]))
    return len(steps) > 1 and not (steps == steps[0]).all()


def _dascore_fails(spool, case, done, step) -> bool:
    """
    Whether a plan or report along time meets one of dascore's own
    failures, which daso3 does not follow (reported):
    - durations with no step beside durations in runs: `_cell_seams`
      raises TypeError converting a NaT step;
    - a chunk of files holding durations with no step, which the index
      may hold on an exact fractional grid: `grid_fits` raises
      NotImplementedError on a pandas Timedelta;
    - number-timed segments beside absolute times: `_kind_parts` raises
      TypeError coercing them.
    """
    name, args, _ = step
    along = set(args) if isinstance(args, dict) else {args}
    if name not in ("chunk", "gaps", "coverage") or "time" not in along:
        return False
    held = [(p, where) for p, where in _held(case, done) if "time" in p["dims"]]
    durations = [(p, where) for p, where in held if p["time"][0] == "timedelta64[ns]"]
    stepless = [(p, where) for p, where in durations if _irregular(p)]
    if stepless and any(_in_runs(p) for p, _ in durations):
        return True
    if name == "chunk" and any(where == "directory" for _, where in stepless):
        return True
    runs = any(_in_runs(p) and p["time"][0] in ("float", "int") for p, _ in held)
    contents = spool.get_contents()
    if not runs or "time_min" not in contents or contents["time_min"].dtype != object:
        return False
    rows = zip(contents["time_min"], contents["time_step"], strict=True)
    return any(isinstance(lo, float) and step is pd.NaT for lo, step in rows)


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
    return _index(spool, args, rng), None


def _labels_beside_runs(case) -> bool:
    """Whether some patch holds time as irregular labels, another in runs."""
    steps = [np.diff(values) for _, values in _times(case)]
    irregular = any(len(x) and not (x == x[0]).all() for x in steps)
    runs = any(p["runs"] == "time" and "time" in p["dims"] for p in case["patches"])
    return irregular and runs


def _plan_accident(case, done, step) -> bool:
    """
    Whether a step meets a plan accident daso3 no longer follows
    (docs/deviations.md): a re-plan along durations, or along time where a
    coordinate rides it, or a plan along time where one rides it of rows a
    selection marked trimmed (whose members merge with their source rows
    as a re-plan's do); and a sample selection of a plan's outputs where
    time holds irregular labels beside runs.
    """
    name, args, kwargs = step
    if name == "select" and kwargs.get("samples"):
        planned = any(s[0] in ("chunk", "concatenate") for s in done)
        return planned and _labels_beside_runs(case)
    if name not in ("chunk", "concatenate"):
        return False
    joined = any(s[0] == "union" for s in done)
    # the patches the spool may hold, a union's among them
    held = case["patches"] + [
        x for s in done if s[0] == "union" for x in spool_case(s[1])["patches"]
    ]
    timed = [p for p in held if "time" in p["dims"]]
    dims = set(args)
    durations = any(p["time"][0] == "timedelta64[ns]" for p in timed) or joined
    riders = any(p["rider"] for p in timed)
    if "time" not in dims:
        return False
    if any(s[0] in ("chunk", "concatenate") and set(s[1]) & dims for s in done):
        return durations or riders
    # a selection trims rows only where it names a coordinate
    trims = {"time", "distance", "label", "channel"}
    return riders and any(s[0] == "select" and set(s[1]) & trims for s in done)


def run_spool_chain(dc, case, steps, root=None):
    """Build the case's spool with dc and run the chain; every step's result."""
    spool = build_spool(dc, case, root)
    out = [_seen(spool)]
    rng = np.random.default_rng(len(steps))
    for k, step in enumerate(steps):
        planned = step[0] in ("chunk", "concatenate")
        if (
            _plan_accident(case, steps[:k], step)
            or (planned and _unchecked(spool, steps[:k]))
            or _dascore_fails(spool, case, steps[:k], step)
        ):
            out.append(_seen(spool))
            continue
        spool, report = _step(dc, spool, step, rng, root)
        out.append(_seen(spool) if report is None else report)
        if isinstance(spool, dascore.Patch):
            break
    return out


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
    rng = np.random.default_rng(len(steps))
    for name, args, kwargs in steps:
        if name == "update":
            folder = edit(path, args, kwargs["seed"], case)
            if kwargs["how"] == "scoped":
                base = base.update(paths=[folder], progress=None)
            else:
                retry = kwargs["how"] == "retry"
                base = base.update(retry_unreadable=retry, progress=None)
            spool = base
        elif name == "select":
            spool = spool.select(**args, **kwargs)
        elif name == "sort":
            spool = spool.sort(args)
        else:
            spool = _index(spool, args, rng)
        out.append(_read_now(spool))
        if isinstance(spool, dascore.Patch):
            spool = base
    return out
