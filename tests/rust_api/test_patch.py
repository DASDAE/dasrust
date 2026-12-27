"""
The Rust API's patch operations (`crates/dasrust`) against dasrust's Python
patch, which the boundary suite keeps equal to dascore's: select by value
and by sample on numeric and text coordinates, transposes and attrs
updates, their ids and their refusals, through `_engine._rust_api`.

Each query is one the Rust API states: a range of numbers, times or
durations, text labels, a glob, or samples.
"""

import re
from fnmatch import fnmatchcase
from pathlib import Path

import numpy as np
import pytest
from dascore.utils.downloader import fetch

import dasrust
from boundary import run
from core.coord_cases import _data, build_manager, manager_case
from dasrust import _engine

RUST = _engine._rust_api
GLOBS = ["a*", "x?", "[ab]*", "[^a]*", "*", "[z-a]", "[abc", "été", "nope"]
NSLC_GLOBS = ["AN*", "?EP", "[AU]*", "*", "[^A]*", "B?Z", "*0", "FDSN:IU_*", "[X"]
NETWORKS = ["IU", "UW", "XX", "N4"]
STATIONS = ["ANMO", "SEP", "ANTO", "B01"]
LOCATIONS = ["", "00", "10"]
COMPONENTS = ["BHZ", "BHN", "HHZ", "EHZ"]
NSLC = ("source_id", "network", "station", "location", "component")


def _pick(rng, options):
    return options[int(rng.integers(len(options)))]


def _both(call, patch):
    """What the Rust API and the Python patch each give for `call`."""
    return run(call, RUST, patch), run(call, None, patch)


def _assert_same(rust, python, same=np.testing.assert_array_equal):
    """The Rust answer matches the Python patch, its data as `same` compares
    them, or its refusal's class.
    """
    if python.error is not None:
        assert rust.error is not None, (
            f"Rust selects where Python raises {python.error!r}"
        )
        assert isinstance(python.error, type(rust.error)), (rust.error, python.error)
        return
    assert rust.error is None, f"Rust raises {rust.error!r}"
    got, patch = rust.value, python.value
    assert got["dims"] == patch.dims
    data = np.asarray(patch.data)
    assert got["data"].dtype == data.dtype
    same(got["data"], data)
    assert list(got["coords"]) == list(patch.coords.coord_map)
    for name, coord in patch.coords.coord_map.items():
        held = got["coords"][name]
        assert held["dims"] == patch.coords.dim_map[name], name
        assert held["data_id"] == coord.data_id, name
        assert held["values"].dtype == coord.values.dtype, name
        np.testing.assert_array_equal(held["values"], coord.values, err_msg=name)
        assert held["units"] == coord.units, name
        assert repr(held["step"]) == repr(coord.step), name
    dumped = patch.attrs.model_dump()
    assert list(got["attrs"]) == list(dumped)
    for key, value in got["attrs"].items():
        held = dumped[key]
        assert value == held or (value != value and held != held), key


# The refusals the Rust API words itself: a part of dascore's words, and how to
# find its own (docs/deviations.md, "Refusals name what the Rust API has")
OWN_WORDS = {
    # of processing
    "must be passed as a tuple of the form": "so say along which one its labels lie",
    "Scipy decimation failed": "^decimate: ",
    "dimension name in args or kwargs": "The patch has the dimensions",
    "input dimensions are not found in the patch": "The patch has the dimensions",
    "is not in patch dimensions": "The patch has the dimensions",
    "is not evenly sampled as required by": "sampled as required by|not cross from one",
    "is not sorted as required by _get_dx": "is not sorted. Put the samples in",
    "to use get_next_index": "finds its sources along rising labels",
    "is out of bounds for NumericCoord": "^correlate finds no source|^The band of",
    "A NaN or NaT value has no index": "^correlate finds no source at",
    "did not contain a loop with": "holds numbers, and a time finds no source",
    "must be at least a 2D patch": "takes a patch of two dimensions",
    "dft cannot transform": "cannot transform",
    "x must be real": "takes real samples, and these are complex",
    "x must be a real": "takes real samples, and these are complex",
    "only one real axis allowed": "both hold the frequencies from zero up",
    "Only dft(output='FFT') can be": "inverts the complex spectrum that dft gives",
    # (a notch at 0 is refused whatever the length)
    "greater than padlen": "samples, and the filter needs at least|is not stable",
    "Filter not stable due to": "The filter is not stable",
    "requires at least one filter limit": "pass_filter needs a limit",
    "Low filter param must be": "The low limit of a filter, .*, must be below",
    "filter critical frequencies must be": "must lie between 0 and .*, half the",
    "w0 should be such that": "must lie above 0 and no higher than half",
    "possible filter bounds are": "must lie between 0 and .*, half the sampling",
    "possible filter values are": "must lie between 0, left out, and .*, half the",
    "division by zero": "must not be 0|would leave no sample|^division by zero$",
    "invalid number of data points": "takes a positive number of samples",
    "Cannot use units on dimension  because": "Cannot use units on dimension .+ bec",
    "to_units are not specified": "and these have none. Give a plain number",
    "to_unit must be a unit": "The units of .* hold a number",
    "Both inputs must be quantities": "is neither in the units of the dimension",
    "slice step cannot be zero": "the factor must be 1 or more",
    "Shape of array too small": "differentiate needs at least",
    "must not contain infs or NaNs": "fits no line to an infinite sample",
    "zero-size array to reduction": "has no samples, so none is the largest",
    "normalize(norm='bit')": "The norm 'bit' scales",
    "Window size (": "The window holds .* samples, more than",
    "When samples==True": "is a whole number of them",
    "larger than coordinate length": "holds .* samples, more than the",
    "Window must have at least": "A window along .* must hold",
    "Cannot compare PlainQuantity": "one window has units and the other has none",
    "A len 2 or 4 sequence": "A band has two or four",
    "need at least one array to stack": "has no samples|needs a trace along",
    "rename them with rename_coords": "give them other names first",
    "range is not an array": "No frequency lies in the range",
    # of selections, spools and merges
    "Only 1 dimensional coordinates": "Only coordinates of one dimension select",
    "Range values must be": "which text does not select",
    "Range indices must be": "which text does not select",
    "Boolean mask for coordinate": "The mask has",
    "samples=True selections are": "Samples are selected along coordinates alone",
    "Update the root spool and": "Update that one, and make this one of it again",
    "accepts range selectors": "does not select along .* are selected by a range",
    "Try using spool.chunk with": 'merge under the conflict policy "drop"',
    "Cannot merge models": 'conflict policy "drop" or "keep_first"',
    "The chunk value for": "The length for .* must be finite",
    "Chunk value must be": "The length of a window must be",
    "When chunk value is None": "Give their length",
    "using the `conflict` argument": 'conflict policy "drop" or|in different units',
    "on_missing_dim='drop'": 'Set on_missing_dim to "drop"',
    "keep_partial=True": "or keep_partial to keep parts",
    "Cant chunk when overlap": "must be less than their length",
}


def _own_words(rust, python):
    """Whether a refusal is one the Rust API words itself, as it must then."""
    for theirs, ours in OWN_WORDS.items():
        if theirs in str(python):
            assert re.search(ours, str(rust)), (rust, python)
            return True
    return False


def _assert_words(rust, python):
    """A refusal has dascore's message, a time as it reads and not as the call
    that makes it, or one of the Rust API's own.
    """
    said = re.sub(r"np\.datetime64\('(.*?)'\)", r"\1", str(python))
    assert _own_words(rust, python) or str(rust) == said


def _selected(queries, samples=False):
    """A select call for `_both`: through the Rust API, or on the patch."""

    def call(rust, patch):
        if rust is not None:
            return rust.select(patch, queries, samples=samples)
        return patch.select(samples=samples, **queries)

    return call


def _transposed(dims):
    """A transpose call for `_both`."""

    def call(rust, patch):
        return patch.transpose(*dims) if rust is None else rust.transpose(patch, *dims)

    return call


def _updated(attrs):
    """An attrs update for `_both`."""

    def call(rust, patch):
        if rust is None:
            return patch.update_attrs(**attrs)
        return rust.update_attrs(patch, **attrs)

    return call


def _label(value):
    """A label as both take it: a Python number, a time in nanoseconds, or
    an open end for a null, spelled None as the Rust API spells it in an id;
    `...` for a number past what the Rust API holds.
    """
    if isinstance(value, np.datetime64 | np.timedelta64):
        if np.isnat(value):
            return None
        return value.astype(f"{value.dtype.kind}8[ns]")
    if isinstance(value, np.integer | int):
        value = int(value)
        return value if -(2**63) <= value < 2**63 else ...
    if isinstance(value, np.floating | float):
        return None if value != value else float(value)
    return ...


def _end(rng, coord):
    """A range end: a label, between two, past the ends, or open; only open
    on a coordinate whose labels are not known.
    """
    values = np.asarray(coord.values).ravel() if not coord._partial else []
    choice = rng.random()
    if not len(values) or choice < 0.15:
        return None
    label = values[int(rng.integers(len(values)))]
    other = values[int(rng.integers(len(values)))]
    kind = values.dtype.kind
    if choice < 0.6 or kind not in "iufmM":
        return _label(label)
    if kind in "mM":
        step = np.timedelta64(int(rng.integers(-3, 4)), "ns")
        return _label(label.astype(f"{kind}8[ns]") + step)
    if choice < 0.8:
        return _label((float(label) + float(other)) / 2)
    span = float(np.nanmax(values)) - float(np.nanmin(values))
    return _label(float(np.nanmax(values)) + _pick(rng, [-1, 1]) * (span + 1))


def _text(rng, coord, globs):
    """A label of the coordinate or none, a list of them, or a glob."""
    values = [str(v) for v in np.asarray(coord.values).ravel()]

    def label():
        return _pick(rng, values) if values and rng.random() < 0.9 else "nope"

    choice = rng.random()
    if choice < 0.35:
        return label()
    if choice < 0.65:
        return [label() for _ in range(int(rng.integers(0, 4)))]
    return _pick(rng, globs)


def _query(rng, coord, globs=GLOBS):
    """A value query for a coordinate, or None where the Rust API has none."""
    if np.dtype(coord.dtype).kind == "U":
        if rng.random() < 0.1:
            return (None, None)
        return _text(rng, coord, globs)
    ends = (_end(rng, coord), _end(rng, coord))
    return None if ... in ends else ends


def _samples(rng, coord):
    """Samples: a range of positions, open ends among them, or one."""
    n = coord.shape[0] if coord.shape else 1

    def position():
        return int(rng.integers(-n - 2, n + 2))

    start, stop = _pick(rng, [None, position()]), _pick(rng, [None, position()])
    return _pick(rng, [(start, stop), position()])


def _manager_patch(seed):
    """A dasrust patch over a boundary manager case, or None."""
    try:
        cm = build_manager(dasrust, manager_case(seed))
        return dasrust.Patch(data=_data(cm), coords=cm, dims=cm.dims)
    except Exception:
        return None


def _nslc_patch(seed):
    """A `(channel, time)` patch, its channels numbered, with codes as
    MiniSEED's along them, drawn with repeats.
    """
    rng = np.random.default_rng(seed + 4242)
    k, n = int(rng.integers(1, 7)), int(rng.integers(1, 40))
    rows = [
        tuple(_pick(rng, x) for x in (NETWORKS, STATIONS, LOCATIONS, COMPONENTS))
        for _ in range(k)
    ]
    source = [f"FDSN:{a}_{b}_{c}_{d[0]}_{d[1]}_{d[2]}" for a, b, c, d in rows]
    columns = [source, *zip(*rows, strict=True)]
    start = np.datetime64("2023-01-01", "ns") + np.timedelta64(
        int(rng.integers(0, 10**9)), "ns"
    )
    step = np.timedelta64(_pick(rng, [10_000_000, 25_000_000, 10**9]), "ns")
    coords = {
        "channel": np.arange(k),
        "time": dasrust.get_coord(start=start, step=step, shape=(n,)),
    }
    for name, labels in zip(NSLC, columns, strict=True):
        coords[name] = ("channel", np.array(labels))
    data = rng.random((k, n)).astype(np.float32)
    return dasrust.Patch(data=data, coords=coords, dims=("channel", "time"))


def _value_queries(rng, patch, globs=GLOBS):
    """Queries on one or two 1-D coordinates, a missing name now and then."""
    names = [n for n, c in patch.coords.coord_map.items() if c.ndim == 1]
    names += [n for n, c in patch.coords.coord_map.items() if c.ndim > 1][:1]
    queries = {}
    for _ in range(int(rng.integers(1, 3))):
        if not names:
            break
        name = _pick(rng, names)
        query = _query(rng, patch.coords.coord_map[name], globs)
        if query is not None:
            queries[name] = query
    if rng.random() < 0.05:
        queries["nope"] = (None, None)
    return queries


class TestSelectByValue:
    """Ranges, open ends and empty results on the boundary's managers."""

    @pytest.mark.parametrize("case", range(250))
    def test_manager_cases(self, case):
        """Each query selects what the Python patch selects."""
        patch = _manager_patch(case)
        if patch is None:
            pytest.skip("dasrust refuses this case")
        rng = np.random.default_rng(case + 77)
        for _ in range(3):
            queries = _value_queries(rng, patch)
            _assert_same(*_both(_selected(queries), patch))


class TestSelectText:
    """Equality, membership and globs on MiniSEED's text coordinates."""

    @pytest.mark.parametrize("case", range(150))
    def test_nslc(self, case):
        """Text along channel, with a time range and channel numbers."""
        patch = _nslc_patch(case)
        rng = np.random.default_rng(case)
        coords = patch.coords.coord_map
        for _ in range(4):
            queries = {}
            for name in dict.fromkeys(
                _pick(rng, NSLC) for _ in range(_pick(rng, [1, 1, 2]))
            ):
                queries[name] = _text(rng, coords[name], NSLC_GLOBS)
            if rng.random() < 0.4:
                queries["time"] = (_end(rng, coords["time"]), _end(rng, coords["time"]))
            if rng.random() < 0.2:
                queries["channel"] = (_end(rng, coords["channel"]), None)
            _assert_same(*_both(_selected(queries), patch))

    @pytest.mark.parametrize("index", range(3))
    def test_read_patches(self, index):
        """The patches the MiniSEED reader makes select alike."""
        patch = dasrust.read(fetch("etna_9n_3chan_10s.mseed"))[index]
        coords = patch.coords.coord_map
        for name in ("seed_id", *NSLC[:-1], "channel"):
            label = str(coords[name].values[0])
            for query in (label, [label, "nope"], "nope", label[:1] + "*"):
                _assert_same(*_both(_selected({name: query}), patch))

    def test_a_text_dimension(self):
        """A text dimension selects its own labels."""
        rng = np.random.default_rng(5)
        labels = np.array([_pick(rng, STATIONS) for _ in range(9)])
        patch = dasrust.Patch(
            data=np.arange(18.0).reshape(9, 2),
            coords={"station": labels, "time": np.arange(2)},
            dims=("station", "time"),
        )
        for query in ["SEP", ["B01", "ANMO"], "A*", "nope", "[S]?P", (None, None)]:
            _assert_same(*_both(_selected({"station": query}), patch))

    @pytest.mark.parametrize(
        "query",
        [
            ["AB*"],
            ["AB01", "CD*"],
            ["AB0[^1]", "nope", "A?"],
            np.array(["AB0?", "A*"]),
            ["A*"],
            "A[*]",
        ],
    )
    def test_patterns_among_labels(self, query):
        """An item selects the labels it equals, and those it matches."""
        labels = ["AB01", "AB02", "CD01", "A*", "A?", "AB01"]
        patch = dasrust.Patch(
            data=np.arange(6.0), coords={"station": labels}, dims=("station",)
        )
        _assert_same(*_both(_selected({"station": query}), patch))


class TestSelectBySample:
    """Samples, as `select(samples=True)` reads them."""

    @pytest.mark.parametrize("case", range(150))
    def test_manager_cases(self, case):
        """Ranges, open ends and single samples."""
        patch = _manager_patch(case)
        if patch is None:
            pytest.skip("dasrust refuses this case")
        rng = np.random.default_rng(case + 99)
        names = list(patch.coords.coord_map)
        for _ in range(3):
            count = _pick(rng, [1, 1, 2]) if names else 0
            picked = dict.fromkeys(_pick(rng, names) for _ in range(count))
            queries = {n: _samples(rng, patch.coords.coord_map[n]) for n in picked}
            _assert_same(*_both(_selected(queries, samples=True), patch))

    @pytest.mark.parametrize("case", range(40))
    def test_nslc(self, case):
        """Channels and times by sample, text coordinates too."""
        patch = _nslc_patch(case)
        rng = np.random.default_rng(case + 5)
        for name in ("channel", "time", "station"):
            queries = {name: _samples(rng, patch.coords.coord_map[name])}
            _assert_same(*_both(_selected(queries, samples=True), patch))


def _array(rng, coord):
    """Labels of the coordinate as an array, repeated and in any order, some
    it has none of, or a mask; None where the Rust API has none.
    """
    if coord._partial and coord.ndim == 1:  # (which answers neither)
        return _pick(rng, [np.ones(len(coord), bool), np.array([1.0])])
    values = np.asarray(coord.values)
    if coord._partial or values.ndim != 1 or values.dtype.kind not in "ifmMU":
        return None
    n, kind = len(values), values.dtype.kind
    if rng.random() < 0.3:
        return rng.random(n) < 0.5
    picked = values[rng.integers(0, n, int(rng.integers(0, 6)))] if n else values
    if kind == "U":
        return np.array([*picked, "nope"])  # (as wide as the longest)
    if kind in "mM":
        return picked.astype(f"{kind}8[ns]") + np.timedelta64(
            _pick(rng, [0, 0, 1]), "ns"
        )
    return picked.astype(_pick(rng, ["i8", "f8"]) if kind == "i" else "f8")


class TestSelectByArray:
    """Labels and masks, and positions with `samples=True`."""

    @pytest.mark.parametrize("make", [_manager_patch, _nslc_patch])
    @pytest.mark.parametrize("case", range(100))
    def test_labels_and_masks(self, make, case):
        """Each array selects what it selects of the Python patch."""
        patch = make(case)
        if patch is None:
            pytest.skip("dasrust refuses this case")
        rng = np.random.default_rng(case + 11)
        for name, coord in patch.coords.coord_map.items():
            if (array := _array(rng, coord)) is not None:
                _assert_same(*_both(_selected({name: array}), patch))

    @pytest.mark.parametrize("case", range(100))
    def test_positions(self, case):
        """Any order, repeated, and outside the dimension."""
        patch = _nslc_patch(case)
        rng = np.random.default_rng(case + 12)
        for name, coord in patch.coords.coord_map.items():
            n = len(coord)
            array = rng.integers(-2, n + 2, int(rng.integers(0, 6)))
            _assert_same(*_both(_selected({name: array}, samples=True), patch))

    def test_an_array_and_a_range(self):
        """Of one dimension, and of two."""
        patch = _nslc_patch(3)
        # (an array as wide as its label, as the Rust API's is)
        labels = np.array(patch.coords.get_array("station")[:1].tolist())
        for other in ({"channel": (1, None)}, {"time": (None, None)}):
            queries = {"station": labels, **other}
            _assert_same(*_both(_selected(queries), patch))

    @pytest.mark.parametrize("case", range(20))
    def test_masks_beside_others(self, case):
        """Each is read on the patch as it was given."""
        patch = _nslc_patch(case)
        rng = np.random.default_rng(case + 13)
        size = len(patch.coords.get_array("channel"))
        mask, other = rng.random((2, size)) < 0.7
        for queries in (
            {"channel": (1, None), "station": mask},
            {"channel": mask, "network": other, "station": "*A*"},
            {"channel": mask, "station": other[:-1]},
        ):
            rust, python = _both(_selected(queries), patch)
            _assert_same(rust, python)
            if python.error is not None:
                _assert_words(rust.error, python.error)

    def test_text_is_a_pattern_too(self):
        """Labels that a patch gives select themselves, and what they match
        as patterns.
        """
        patch = dasrust.Patch(
            data=np.arange(4.0),
            coords={"channel": ["A*", "AB", "A[1]", "A1"]},
            dims=("channel",),
        )
        labels = np.array(["A*", "A[1]"])
        rust, python = _both(_selected({"channel": labels}), patch)
        _assert_same(rust, python)
        assert rust.value["data"].tolist() == [0.0, 1.0, 2.0, 3.0]

    @pytest.mark.parametrize("name", ["channel", "station", "time"])
    @pytest.mark.parametrize("dtype", ["f8", "i8", "U1", "M8[ns]", "m8[ns]"])
    def test_an_empty_array(self, name, dtype):
        """Nothing, whatever its kind."""
        queries = {name: np.array([], dtype)}
        rust, python = _both(_selected(queries), _nslc_patch(0))
        assert rust.error is None and rust.value["data"].size == 0
        _assert_same(rust, python)

    def test_text_on_numbers(self):
        """Refused."""
        queries = {"channel": np.array(["0"])}
        rust, python = _both(_selected(queries), _nslc_patch(0))
        assert isinstance(rust.error, TypeError)
        assert isinstance(python.error, TypeError)

    def test_a_mask_of_another_length(self):
        """Refused with both lengths."""
        patch = _nslc_patch(0)
        mask = np.ones(len(patch.coords.get_array("channel")) + 1, bool)
        rust, python = _both(_selected({"channel": mask}), patch)
        _assert_same(rust, python)
        _assert_words(rust.error, python.error)


class TestPositions:
    """Selections that keep samples apart gather them."""

    def test_unordered_labels(self):
        """Labels out of order keep the positions inside the range."""
        patch = dasrust.Patch(
            data=np.arange(12.0).reshape(6, 2),
            coords={"depth": np.array([5, 1, 4, 2, 6, 3]), "time": np.arange(2)},
            dims=("depth", "time"),
        )
        for query in [(2, 4), (None, 3), (7, 9), (6, None)]:
            _assert_same(*_both(_selected({"depth": query}), patch))

    def test_text_then_a_range_on_one_dimension(self):
        """Two queries of one dimension compose their positions."""
        patch = _nslc_patch(3)
        queries = {"network": ["IU", "XX", "UW"], "channel": (1, None)}
        _assert_same(*_both(_selected(queries), patch))


class TestTranspose:
    """Transposes, with `...`, and their refusals."""

    @pytest.mark.parametrize("case", range(80))
    def test_manager_cases(self, case):
        """Permutations, `...`, a missing or unknown dimension."""
        patch = _manager_patch(case)
        if patch is None:
            pytest.skip("dasrust refuses this case")
        rng = np.random.default_rng(case + 11)
        dims = [patch.dims[i] for i in rng.permutation(len(patch.dims))]
        choice = rng.random()
        if choice < 0.2 and dims:
            dims[int(rng.integers(len(dims)))] = ...
        elif choice < 0.3:
            dims = dims[:-1]
        elif choice < 0.35:
            dims = [*dims, "nope"]
        elif choice < 0.4:
            dims = [...]
        _assert_same(*_both(_transposed(dims), patch))

    @pytest.mark.parametrize(
        "dims",
        [(), ("time", "channel"), (..., "channel"), ("channel", ...), ("time",)],
    )
    def test_nslc(self, dims):
        """A reader's patch turned around, or refused."""
        _assert_same(*_both(_transposed(dims), _nslc_patch(8)))

    def test_the_data_turns_with_the_dims(self):
        """The data comes back in the order of the dims."""
        patch = _nslc_patch(2)
        once = RUST.transpose(patch)
        np.testing.assert_array_equal(once["data"].T, np.asarray(patch.data))


class TestUpdateAttrs:
    """Attrs set, and the data id a change derives."""

    @pytest.mark.parametrize(
        "attrs",
        [
            {"tag": "x"},
            {"tag": ""},
            {"acquisition_key": "IU.a.00.b", "custom": 3},
            {"custom": 1.5, "other": "y"},
            {"tag": "x", "data_id": "mine"},
            {"data_id": "mine"},
            {"origin_id": "there"},
            {"data_units": "m/s"},
            {"data_units": "meter / second", "tag": "x"},
            {"data_units": "strain"},
            {"data_units": "nmile"},
            {"data_units": "m/m"},
            {"data_units": "m**0.3333333333"},
            {"data_units": ""},
            {"extra_units": "meter/second"},
            {},
        ],
    )
    def test_updates(self, attrs):
        """Each update gives the Python patch's attrs and ids, the data's
        units spelled as dascore spells them.
        """
        _assert_same(*_both(_updated(attrs), _nslc_patch(1)))

    @pytest.mark.parametrize(
        ("held", "given"),
        [
            ("nmi", "nmile"),
            ("m/s", "m / s"),
            ("m", "meter"),
            ("m", "mm"),
            ("degC", "K"),
            ("2 m", "m"),
            ("m/m", "dimensionless"),
            ("m", ""),
        ],
    )
    def test_units_change_as_quantities(self, held, given):
        """The data's units change where the quantity does: a nanomile is
        spelled as a nautical mile is, and is another length.
        """
        patch = _nslc_patch(1).update_attrs(data_units=held, data_id="base")
        _assert_same(*_both(_updated({"data_units": given}), patch))

    @pytest.mark.parametrize(
        ("first", "then"),
        [
            ({"custom": 1}, {"custom": 1.0}),
            ({"custom": True}, {"custom": 1}),
            ({"custom": 1}, {"custom": True}),
            ({"custom": None}, {"custom": float("nan")}),
            ({"custom": 1}, {"custom": 2}),
            ({"custom": 1}, {"custom": "1"}),
        ],
    )
    def test_restated(self, first, then):
        """A value restated as dascore compares it keeps the patch's id."""
        patch = _nslc_patch(1).update_attrs(**first)
        _assert_same(*_both(_updated(then), patch))


# Files the Rust API reads natively, in the formats whose read patches it
# selects from: their ids name windows of the stored array.
READ_FILES = (
    "mseed_small",
    "etna_9n_3chan_10s.mseed",
    "h5_simple_2.h5",
    "sample_tdms_file_v4713.tdms",
)


def _read_path(name):
    """The path of a file `READ_FILES` names."""
    if name == "mseed_small":
        return str(Path(__file__).parents[1] / "data" / "mseed_small.mseed")
    return str(fetch(name))


def _chains(patch):
    """Operations in turn on a read patch: windows of windows by sample and
    by value, a transpose or new attrs between, positions before a window.
    """
    first, last = patch.dims[0], patch.dims[-1]
    n = patch.shape[-1]
    labels = patch.coords.get_array(last)
    by_value = (labels[min(10, n - 1)], labels[min(200, n - 1)])
    inner = (labels[min(50, n - 1)], labels[min(100, n - 1)])
    text = [x for x in patch.coords.coord_map if x not in patch.dims][:1]
    samples = [
        [("select", {last: (2, n - 2)}, True), ("select", {last: (1, 5)}, True)],
        [("select", {first: (0, 1)}, True), ("select", {last: (1, 5)}, True)],
        [("select", {last: (1, None)}, True), ("select", {first: 0}, True)],
        [("select", {last: by_value}), ("select", {last: inner})],
        [("select", {last: by_value}), ("select", {last: (1, 5)}, True)],
        [("transpose", ()), ("select", {last: (1, 5)}, True)],
        [
            ("select", {last: (1, 9)}, True),
            ("transpose", ()),
            ("select", {last: (2, 4)}, True),
        ],
        [("update_attrs", {"tag": patch.attrs.tag}), ("select", {last: (1, 5)}, True)],
        [("update_attrs", {"tag": "other"}), ("select", {last: (1, 5)}, True)],
        [("select", {last: (3, 3)}, True), ("select", {last: (0, 1)}, True)],
    ]
    if text:
        label = str(patch.coords.get_array(text[0])[0])
        samples.append(
            [("select", {text[0]: [label]}), ("select", {last: (1, 5)}, True)]
        )
    return samples


def _chained(path, index, ops, scan):
    """A chain for `_both`: through the Rust API's read or scan of `path`,
    or on dasrust's read.
    """

    def call(rust, _):
        if rust is not None:
            return rust.chain(path, index, ops, scan=scan)
        # a Rust scan's patch is a read's, not yet loaded
        patch = dasrust.read(path)[index]
        for name, *args in ops:
            if name == "select":
                patch = patch.select(samples=bool(args[1:] and args[1]), **args[0])
            elif name == "transpose":
                patch = patch.transpose(*args[0])
            else:
                patch = patch.update_attrs(**args[0])
        return patch

    return call


class TestOnReads:
    """Operations in turn on read and scanned patches: a window of a window
    is counted from the stored array while the patch still is one.
    """

    @pytest.mark.parametrize("scan", [False, True])
    @pytest.mark.parametrize("name", READ_FILES)
    def test_chains(self, name, scan):
        """Each chain gives what dasrust's patch gives, ids included."""
        path = _read_path(name)
        patch = dasrust.read(path)[0]
        for ops in _chains(patch):
            rust, python = _both(_chained(path, 0, ops, scan), None)
            _assert_same(rust, python)


class TestRefusals:
    """Refusals raise dascore's classes and messages."""

    def _refused(self, call, patch):
        rust, python = _both(call, patch)
        _assert_same(rust, python)
        assert python.error is not None
        _assert_words(rust.error, python.error)

    def test_a_range_of_text(self):
        """Text takes no range, nor numbers, each library saying what it
        takes in its own words.
        """
        asked = {"range selection": (1, 2), "selection by number": np.array([0])}
        for what, query in asked.items():
            refused = _both(_selected({"station": query}), _nslc_patch(0))
            _assert_same(*refused)
            for outcome in refused:
                said = str(outcome.error).split(". ")[0]
                assert said == f"String coordinates do not support {what}"

    @pytest.mark.parametrize("query", ["A", "A*", "", [], ["A"], ["A", "B", "C"]])
    def test_text_of_numbers(self, query):
        """Text asked of numbers is refused as a range."""
        self._refused(_selected({"channel": query}), _nslc_patch(0))

    def test_two_labels_of_numbers(self):
        """Two labels of numbers are a range that does not compare."""
        _assert_same(*_both(_selected({"channel": ["A", "B"]}), _nslc_patch(0)))

    def test_an_unknown_coordinate(self):
        """A name no coordinate has."""
        self._refused(_selected({"depth": (1, 2)}), _nslc_patch(0))

    def test_a_coordinate_of_two_dimensions(self):
        """Only 1-D coordinates select."""
        patch = dasrust.Patch(
            data=np.zeros((2, 3)),
            coords={
                "channel": np.arange(2),
                "time": np.arange(3),
                "quality": (("channel", "time"), np.zeros((2, 3))),
            },
            dims=("channel", "time"),
        )
        self._refused(_selected({"quality": (0, 1)}), patch)

    def test_samples_of_one_dimension_twice(self):
        """Two coordinates of a dimension cannot both be asked by samples."""
        call = _selected({"channel": (0, 1), "station": (0, 1)}, samples=True)
        self._refused(call, _nslc_patch(0))

    @pytest.mark.parametrize("dims", [("time",), ("depth", "time"), (..., ...)])
    def test_transposes(self, dims):
        """A missing, unknown or doubled dimension."""
        self._refused(_transposed(dims), _nslc_patch(0))


class TestDeviations:
    """The Rust API's differences from dascore (`docs/deviations.md`, "The
    Rust API").
    """

    @pytest.mark.parametrize(
        ("query", "kept"),
        [
            ("AB0[!1]", [0, 3]),
            ("[!A]*", [0, 1, 3]),
            (["CD*", "AB0[!1]"], [0, 2, 3]),
            (np.array(["AB0[!1]"]), [0, 3]),
        ],
    )
    def test_text_follows_one_glob_rule(self, query, kept):
        """A pattern is Unix-style, as `fnmatch` reads it: `[!...]` is one
        character outside the set, as `[^...]` is. dascore keeps `kept`,
        reading it as a set holding `!`, so the ids differ too.
        """
        stations = ["AB01", "AB02", "CD01", "AB01"]
        patch = dasrust.Patch(
            data=np.arange(8.0).reshape(4, 2),
            coords={
                "channel": np.arange(4),
                "time": np.arange(2),
                "station": ("channel", stations),
            },
            dims=("channel", "time"),
        )
        patterns = [query] if isinstance(query, str) else query
        wanted = [s for s in stations if any(fnmatchcase(s, p) for p in patterns)]
        rust, python = _both(_selected({"station": query}), patch)
        _, exact = _both(_selected({"station": sorted(set(wanted))}), patch)
        assert rust.error is None, rust.error
        np.testing.assert_array_equal(rust.value["data"], exact.value.data)
        for name, coord in exact.value.coords.coord_map.items():
            np.testing.assert_array_equal(
                rust.value["coords"][name]["values"], coord.values
            )
        held = python.value.coords.get_array("channel")
        assert list(held) == kept
        assert list(held) != list(exact.value.coords.get_array("channel"))
        assert rust.value["attrs"]["data_id"] != python.value.attrs.data_id

    def test_update_attrs_takes_values_unvalidated(self):
        """Attrs are kept as given, where dascore validates them, the data's
        units but where the units core leaves them to pint.
        """
        patch = _nslc_patch(0)
        rust, python = _both(_updated({"data_units": "2 m"}), patch)
        assert rust.value["attrs"]["data_units"] == "2 m"
        assert python.value.attrs.data_units.magnitude == 2
        assert rust.value["attrs"]["data_id"] != python.value.attrs.data_id
        rust, python = _both(_updated({"tag": 5}), patch)
        assert rust.value["attrs"]["tag"] == 5
        assert python.error is not None

    @pytest.mark.parametrize(("held", "given"), [("Hz", "1/s"), ("km", "1000 m")])
    def test_units_spelled_otherwise_stamp_update_attrs(self, held, given):
        """Units given that are the units held as a quantity, spelled
        otherwise, are no change to dascore's update_attrs, but the patch it
        builds stamps the id dascore's update derives over its attrs; the
        Rust API derives update_attrs's.
        """
        patch = _nslc_patch(1).update_attrs(data_units=held, data_id="base")
        rust, python = _both(_updated({"data_units": given}), patch)
        ids = rust.value["attrs"]["data_id"], python.value.attrs.data_id
        assert "base" not in ids
        assert ids[0] != ids[1]

    def test_units_left_to_pint_change_as_text(self):
        """Units the core leaves to pint compare as text: degC on the °C
        dascore spells it is a change.
        """
        patch = _nslc_patch(1).update_attrs(data_units="degC", data_id="base")
        rust, python = _both(_updated({"data_units": "degC"}), patch)
        assert python.value.attrs.data_id == "base"
        assert rust.value["attrs"]["data_id"] != "base"
        assert rust.value["attrs"]["data_units"] == "degC"

    @pytest.mark.parametrize(
        "queries",
        [
            {"channel": (np.datetime64(0, "ns"), None)},
            {"time": (0, None)},
            {"channel": np.array([0], "M8[ns]")},
            {"time": np.array([0])},
            {"time": np.array([0], "m8[ns]")},
        ],
    )
    def test_labels_of_another_kind_are_refused(self, queries):
        """A time on numbers, and a number on times."""
        rust, python = _both(_selected(queries), _nslc_patch(0))
        assert isinstance(rust.error, TypeError)
        assert python.error is None

    def test_an_open_end_is_spelled_none(self):
        """A derived id spells an open end None, which dascore gives `...`
        an id other than.
        """
        patch = dasrust.Patch(
            data=np.arange(12.0).reshape(3, 4),
            coords={"distance": np.array([3.0, 1.0, 2.0]), "time": np.arange(4)},
            dims=("distance", "time"),
        )
        rust, python = _both(_selected({"distance": (None, 2.5)}), patch)
        _assert_same(rust, python)
        ellipsis = patch.select(distance=(..., 2.5)).attrs.data_id
        assert ellipsis != python.value.attrs.data_id
