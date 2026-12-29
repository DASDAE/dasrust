"""
The Rust API's processing methods against dasrust's Python patch, which the
boundary suite keeps equal to dascore's, through `_engine._rust_api`: the
data, the coordinates, the history and ids, and what each refuses.

Kernels both run are compared exactly. The Rust API designs its filters
itself, in its own order of operations, so its sections differ from scipy's
in the last bits, and a filtered sample by `_close`'s bounds.
"""

import functools
import itertools
import os
import re
import subprocess
import sys
from fractions import Fraction

import numpy as np
import pytest
from dascore import patch_function
from dascore.exceptions import (
    CoordDataError,
    CoordError,
    ParameterError,
    PatchCoordinateError,
    UnitError,
)
from dascore.units import get_quantity as q
from scipy.signal import (
    cheby1,
    firwin,
    get_window,
    iirfilter,
    iirnotch,
    sos2tf,
    sosfilt_zi,
)

import dasrust
from dasrust import _engine
from rust_api.test_patch import _assert_same, _both, _own_words, run

RUST = _engine._rust_api
FLOATS = ("float64", "float32")
INTS = ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64")


def _close(bound, single=2e-7):
    """Compare data to within `bound` of the largest input sample, 1000, and
    float32 data to within `single` of it more: by default one rounding of
    it to float32.
    """

    def same(got, expected):
        rounding = 1000 * single if expected.dtype == np.float32 else 0
        np.testing.assert_allclose(
            got, expected, rtol=0, atol=1000 * bound + rounding, equal_nan=True
        )

    return same


def _called(name, *args, **kwargs):
    """A call of one method for `_both`."""

    def call(rust, patch):
        if rust is not None:
            return getattr(rust, name)(patch, *args, **kwargs)
        return getattr(patch, name)(*args, **kwargs)

    return call


def _time(n, step=10_000_000):
    """`n` times, 10 ms apart by default, so 50 Hz is the Nyquist frequency."""
    start = np.datetime64("2023-01-01", "ns")
    return dasrust.get_coord(start=start, step=np.timedelta64(step, "ns"), shape=(n,))


def _patch(shape=(3, 400), dtype="float64", seed=0, dims=("distance", "time")):
    """Noise to 1000 over evenly spaced times (10 ms) and distances (2 m)."""
    rng = np.random.default_rng(seed)
    data = rng.uniform(-1000, 1000, shape)
    if not dtype.startswith("float"):
        low, high = np.iinfo(dtype).min, np.iinfo(dtype).max
        data = np.clip(data, low, high)
    lengths = dict(zip(dims, shape, strict=True))
    coords = {
        "time": _time(lengths.get("time", 0)),
        "distance": dasrust.get_coord(
            start=0.0, step=2.0, shape=(lengths.get("distance", 0),), units="m"
        ),
        "shot": np.arange(lengths.get("shot", 0)),
    }
    coords = {name: coords[name] for name in dims}
    return dasrust.Patch(data=data.astype(dtype), coords=coords, dims=dims)


def _refused_alike(rust, python):
    """A refusal has dascore's class, and its message but for how it shows
    coordinates, or one of the Rust API's own.
    """
    if python.error is not None:
        assert type(rust.error) is type(python.error)
        if _own_words(rust.error, python.error):
            return
        said = str(python.error)
        if "missing required coordinates" in said:
            # in a set's order
            assert sorted(str(rust.error)) == sorted(said)
            return
        said = re.sub(r"NumericCoord\(.* \)", "the coordinate", said)
        assert str(rust.error).split() == said.split()


def _check(call, patch, bound=1e-12, single=2e-7):
    """The Rust API gives what the Python patch gives, refusals by their
    class and message.
    """
    rust, python = _both(call, patch)
    _assert_same(rust, python, _close(bound, single))
    _refused_alike(rust, python)


class TestDesign:
    """Sections and start states against scipy's."""

    @pytest.mark.parametrize("corners", [0, 1, 2, 3, 4, 5, 8, 11])
    @pytest.mark.parametrize(
        "low, high",
        [
            (None, 0.2),
            (None, 1e-4),
            (None, 0.9999),
            (0.2, None),
            (1e-4, None),
            (0.9999, None),
            (0.1, 0.3),
            (0.01, 0.9),  # wide: an odd order has two real poles
            (1e-4, 2e-4),
            (0.4, 0.4001),
            (0.99, 0.9999),
        ],
    )
    def test_scipys_sections(self, corners, low, high):
        """Every coefficient is scipy's to 1e-13, and the gain to as many of
        its own digits; the start states are scipy's for these sections.
        """
        kinds = {(True, False): "low", (False, True): "high"}
        band = [x for x in (low, high) if x is not None]
        kind = kinds.get((low is None, high is None), "band")
        expected = iirfilter(corners, np.squeeze(band), btype=kind, output="sos")
        sections, start, edge = RUST.butterworth(corners, low, high)
        sections = np.array(sections)
        got = np.insert(sections, 3, 1.0, axis=1)
        np.testing.assert_allclose(got[0, :3], expected[0, :3], rtol=1e-11, atol=0)
        np.testing.assert_allclose(got[1:], expected[1:], rtol=0, atol=1e-13)
        np.testing.assert_allclose(got[0, 3:], expected[0, 3:], rtol=0, atol=1e-13)
        np.testing.assert_allclose(start, sosfilt_zi(got), rtol=1e-12, atol=1e-13)
        lacking = min((expected[:, 2] == 0).sum(), (expected[:, 5] == 0).sum())
        assert edge == 3 * (2 * len(expected) + 1 - lacking)

    @pytest.mark.parametrize("corners", [1, 2, 3, 4, 5])
    def test_a_band_about_the_middle(self, corners):
        """Its poles lie in pairs as far from the unit circle, which scipy
        orders by their last bits: the same filter in sections of another
        order.
        """
        expected = iirfilter(corners, [0.2, 0.8], btype="band", output="ba")
        sections = np.insert(np.array(RUST.butterworth(corners, 0.2, 0.8)[0]), 3, 1, 1)
        for got, whole in zip(sos2tf(sections), expected, strict=True):
            np.testing.assert_allclose(got, whole, rtol=0, atol=1e-13)


class TestPassFilter:
    """`pass_filter` along either axis of each dtype, by every option."""

    @pytest.mark.parametrize("dtype", INTS)
    def test_integers_are_filtered_as_float64(self, dtype):
        """Whose ends would wrap in the integers' dtype (DASDAE/dasrust#24)."""
        info = np.iinfo(dtype)
        steps = np.random.default_rng(3).integers(0, 5, (3, 400))
        data = np.array([info.min, info.max // 2, info.max], dtype)[steps % 3]
        patch = _patch().new(data=data)
        floats = patch.new(data=data.astype("float64"))
        got = RUST.pass_filter(patch, time=(2, 20))["data"]
        expected = np.asarray(floats.pass_filter(time=(2, 20)).data)
        bound = 1e-12 * np.abs(expected).max()
        np.testing.assert_allclose(got, expected, rtol=0, atol=bound)

    @pytest.mark.parametrize("corners", [1, 2, 4, 5])
    @pytest.mark.parametrize("band", [(None, 0.005), (0.005, None), (0.005, 0.01)])
    def test_corners_near_zero(self, corners, band):
        """At a ten-thousandth of the Nyquist frequency the same sections
        differ by more in what they make, as rounding a coefficient does.
        """
        _check(_called("pass_filter", corners=corners, time=band), _patch(), 1e-9)

    def test_the_shortest_lane(self):
        """One sample past the extension runs, and the extension is refused."""
        call = _called("pass_filter", time=(None, 10))
        for n in (15, 16):
            _check(call, _patch((2, n)))

    def test_a_short_record(self):
        """The error says how many samples the filter needs, and what to do."""
        call = functools.partial(RUST.pass_filter, _patch((2, 27)), time=(1.5, 15.0))
        said = (
            "time has 27 samples, and the filter needs at least 28. Use a longer "
            "record or fewer corners, or turn zerophase off."
        )
        with pytest.raises(ValueError, match=re.escape(said)):
            call()
        for options in ({"corners": 2}, {"zerophase": False}):
            assert call(**options)["data"].shape == (2, 27)

    @pytest.mark.parametrize("dtype", FLOATS)
    def test_a_float32_step(self, dtype):
        """Limits rounded to float32 with a float32 coordinate's step."""
        labels = np.arange(300, dtype="float32") * np.float32(0.1)
        coord = dasrust.get_coord(
            start=np.float32(0), step=np.float32(0.1), shape=labels.shape
        )
        data = np.asarray(_patch((300,), dtype, dims=("time",)).data)
        patch = dasrust.Patch(data=data, coords={"depth": coord}, dims=("depth",))
        _check(_called("pass_filter", depth=(0.3, 1.7)), patch)

    def test_past_what_is_designed(self):
        """An order float64 cannot hold is refused, where dascore's data are
        NaN (docs/deviations.md).
        """
        call = _called("pass_filter", corners=600, zerophase=False, time=(1, 2))
        rust, python = _both(call, _patch((1, 400)))
        assert np.isnan(np.asarray(python.value.data)).all()
        assert isinstance(rust.error, ValueError)

    def test_a_band_below_the_floats(self):
        """Corners whose product underflows are refused, as dascore refuses
        them in other words.
        """
        call = _called("pass_filter", corners=1, time=(1e-200, 2e-200))
        rust, python = _both(call, _patch((1, 400)))
        assert type(rust.error) is type(python.error) is ValueError

    def test_history_is_added_to(self):
        """A second call's line and id follow the first's, and one line held
        as a string is its characters, as dascore takes it.
        """
        patch = _patch().pass_filter(time=(None, 20))
        call = _called("pass_filter", corners=2, time=(1, None))
        _check(call, patch)
        _check(call, patch.update_attrs(history="read"))


class TestNotchFilter:
    """`notch_filter`, its one section within a rounding of scipy's."""

    @pytest.mark.parametrize("quality", [0.5, 2.0, 30.0, 1e4])
    def test_scipys_section(self, quality):
        """The coefficients over the band, its ends but zero too."""
        for at in (1e-6, 1e-3, 0.1, 0.25, 0.5, 0.77, 0.999, 1.0):
            b, a = iirnotch(at, quality)
            got = RUST.notch(at, quality)
            np.testing.assert_allclose(got, [*b, *a[1:]], rtol=0, atol=5e-16)

    @pytest.mark.parametrize("shape", [(2, 10), (2, 9), (0, 400), (1, 400)])
    def test_shapes(self, shape):
        """The shortest lane, one too short, and no lanes."""
        _check(_called("notch_filter", q=2.0, time=20.0), _patch(shape))

    @pytest.mark.parametrize("shape", [(2, 10), (0, 400), (1, 400)])
    def test_at_zero(self, shape):
        """No filter takes out what is constant."""
        _check(_called("notch_filter", q=2.0, time=0), _patch(shape))

    def test_a_short_record(self):
        """The error says how many samples the filter needs."""
        said = (
            "time has 9 samples, and the filter needs at least 10. Use a longer record."
        )
        with pytest.raises(ValueError, match=re.escape(said)):
            RUST.notch_filter(_patch((2, 9)), q=2.0, time=20.0)


def _like(data):
    """These traces of samples 10 ms apart."""
    coords = {"distance": np.arange(float(len(data))), "time": _time(data.shape[1])}
    return dasrust.Patch(data=data, coords=coords, dims=("distance", "time"))


def _with(patch, *samples):
    """The patch with other values at some indices."""
    data = np.array(patch.data)
    for index, value in samples:
        data[index] = value
    return patch.new(data=data)


def _holed(patch):
    """The patch with NaN here and there, and a trace of NaN alone."""
    nan = np.nan
    return _with(patch, (np.s_[0, ::7], nan), (np.s_[1, -1], nan), (2, nan))


def _in_order(patch):
    """The patch, its data copied in C order, as the test hook copies them:
    the order numpy sums samples in is their order in memory.
    """
    return patch.new(data=np.ascontiguousarray(patch.data))


def _transposed(patch):
    """The patch transposed."""
    return _in_order(patch.transpose())


def _uneven(patch, dim="time"):
    """The patch with labels along `dim` on no grid."""
    labels = np.array(patch.get_array(dim))
    later = np.arange(len(labels)) ** 2
    if labels.dtype.kind == "M":
        later = later * np.timedelta64(1, "ms")
    return patch.update_coords(**{dim: labels + later})


def _gapped(patch):
    """The patch with its times a second later from the middle on."""
    times = np.array(patch.get_array("time"))
    times[len(times) // 2 :] += np.timedelta64(1, "s")
    return patch.update_coords(time=times)


def _segments(patch):
    """The patch with its 400 times in two segments, a second apart."""
    times = patch.get_array("time")
    parts = [times[:200], times[200:] + np.timedelta64(1, "s")]
    parts = [dasrust.get_coord(data=part) for part in parts]
    return patch.update_coords(time=dasrust.concat_coords(*parts))


def _riding(patch, dim="time"):
    """The patch with the bounds of a dimension's cells, and numbers, times,
    flags and text riding it, one array of numbers over every dimension.
    """
    labels, units = np.array(patch.get_array(dim)), patch.get_coord(dim).units
    n, step = len(labels), labels[1] - labels[0]
    start, stop = (
        dasrust.get_coord(data=x, units=units) for x in (labels, labels + step)
    )
    later = np.arange(n) * np.timedelta64(1, "s") + np.datetime64("2020-01-01", "ns")
    return patch.update_coords(
        **{f"{dim}_start": (dim, start), f"{dim}_stop": (dim, stop)},
        latitude=(dim, np.linspace(40, 41, n) ** 2),
        count=(dim, np.arange(n) ** 2),
        shot_time=(dim, later),
        good=(dim, np.arange(n) % 3 == 0),
        delay=(dim, np.arange(n) * np.timedelta64(1, "ms")),
        name=(dim, np.array([f"s{i}" for i in range(n)], "<U8")),
        quality=(patch.dims, np.random.default_rng(5).uniform(size=patch.shape)),
    )


def _exact(call, patch):
    """As `_check`, its data bit for bit."""
    rust, python = _both(call, patch)
    _assert_same(rust, python)
    _refused_alike(rust, python)


def _fitted(patch, made):
    """Compare data within the bound of a line fitted in closed form
    (docs/deviations.md).
    """
    held = np.abs(np.asarray(patch.data, "float64"))
    largest = held.max(where=np.isfinite(held), initial=0)

    def same(got, expected):
        bound = 16 * np.finfo(expected.dtype).eps * largest
        np.testing.assert_allclose(got, expected, rtol=0, atol=bound)

    return same


class TestDetrend:
    """`detrend`, a line within the engine's bound of scipy's fit."""

    @pytest.mark.parametrize("kind", ["linear", "constant"])
    def test_long_lanes_missing_samples(self, kind):
        """Summed in numpy's order, so as near where rounding adds up."""
        flat = _patch((2, 10_000)).new(data=np.full((2, 10_000), 0.1))
        patch = _with(flat, ((0, 0), np.nan))
        for held in (patch, _transposed(patch)):
            call = _called("detrend", "time", type=kind)
            rust, python = _both(call, held)
            _assert_same(rust, python, _fitted(held, python.value))

    def test_a_mean_in_float64(self):
        """The mean of float32 samples is taken in float64 where one is
        missing.
        """
        patch = _patch((2, 4), "float32")
        data = [[1e6, 1e6 + 0.125, 1e6 + 0.125, np.nan], [np.nan, 1e38, 2e38, 1e38]]
        patch = patch.new(data=np.array(data, "float32"))
        _exact(_called("detrend", "time", type="constant"), patch)


class TestLevels:
    """`demean`, `standardize` and `normalize`, bit for bit."""

    def test_a_window_past_memory(self):
        """Refused, not attempted."""
        call = _called("normalize", "time", window=10**18 + 1, samples=True)
        rust, python = _both(call, _patch())
        assert isinstance(rust.error, MemoryError)
        assert isinstance(python.error, MemoryError)

    @pytest.mark.parametrize("window", [None, 3])
    @pytest.mark.parametrize("dtype", FLOATS)
    def test_powers_past_the_float(self, dtype, window):
        """A square past the float is an infinity in its windows."""
        loud = {"float32": 1e20, "float64": 1e200}[dtype]
        patch = _with(_patch(dtype=dtype), ((0, 9), loud))
        kwargs = {} if window is None else {"window": window, "samples": True}
        _exact(_called("normalize", "time", **kwargs), patch)


# dascore's window types but `cos` and `ramp`, other names of two of these
TAPERS = (
    *("barthann", "bartlett", "blackman", "blackmanharris", "bohman", "boxcar"),
    *("hamming", "hann", "nuttall", "parzen", "triang"),
)


class TestTaper:
    """`taper`, its windows within rounding of scipy's."""

    @pytest.mark.parametrize("name", TAPERS)
    def test_windows_are_scipys(self, name):
        """Symmetric windows of a few samples and many."""
        for size in (1, 2, 3, 4, 5, 10, 101, 1000):
            got = np.array(RUST.window(name, size))
            expected = get_window(name, size, fftbins=False)
            np.testing.assert_allclose(got, expected, atol=3e-15, rtol=0)

    @pytest.mark.parametrize("none", [0.0, 0, q("0 s"), q("0 percent")])
    def test_a_length_of_zero(self, none):
        """Tapers nothing, at either end or both (docs/deviations.md)."""
        patch = _patch()

        def tapered(ends):
            return RUST.taper(patch, time=ends)["data"]

        for ends in (none, (none, none), (none, None), (None, none)):
            np.testing.assert_array_equal(tapered(ends), patch.data)
        for ends, other in (((none, 0.1), (None, 0.1)), ((0.1, none), (0.1, None))):
            np.testing.assert_array_equal(tapered(ends), tapered(other))

    def test_a_length_of_zero_in_other_units(self):
        """Is refused, as any length is."""
        with pytest.raises(UnitError):
            RUST.taper(_patch(), time=q("0 m"))

    def test_shuffled_labels(self):
        """Labels in no order have no ends (docs/deviations.md)."""
        labels = np.array([4.0, 0.0, 2.0])
        with pytest.raises(CoordError, match="not sorted"):
            RUST.taper(_patch().update_coords(distance=labels), distance=0.1)

    @pytest.mark.parametrize(
        "ends", [0.1, (0.1, 0.3), (None, 0.2), (q("0.45 s"), None)]
    )
    def test_falling_labels(self, ends):
        """The first length is for the end of the lowest label."""
        falling = _patch().sort_coords("time", reverse=True)
        got, expected = (RUST.taper(p, time=ends)["data"] for p in (falling, _patch()))
        np.testing.assert_array_equal(got[:, ::-1], expected)


class TestCalculus:
    """`differentiate` and `integrate`, bit for bit."""

    UNITS = (
        *("m/s", "m", "strain", "rad", "1/s", None, "counts", "s"),
        # a scale, as SEG-Y headers state one
        *("11600 nm/m/s", "10 m", "1e-9/s", "2 m/m", "1.0 m", "10 m**0.33333333333"),
    )
    KINDS = ("velocity", "strain_rate", "displacement", "acceleration", "", "phase")

    @pytest.mark.parametrize(
        "labels, mean",
        [
            (np.arange(4), 1.5),
            (np.arange(4, dtype="int8"), 1.5),
            (np.array([-3, -2]), -2.5),
            (np.array([1, 2, 4], "uint16"), 7 / 3),
            (np.arange(5), 2),
            (np.arange(5, dtype="int16"), 2),
        ],
    )
    def test_the_mean_of_whole_labels(self, labels, mean):
        """Is the label a definite integral leaves (DASDAE/dasrust#34)."""
        labels = np.asarray(labels)
        patch = _patch((2, len(labels))).update_coords(time=labels)
        got = RUST.integrate(patch, "time", definite=True)["coords"]
        assert got["time"]["values"].dtype == "float64"
        assert got["time"]["values"].tolist() == [mean]
        for end, value in (("min", labels.min()), ("max", labels.max())):
            held = got[f"pre_integrate_time_{end}"]["values"]
            assert (held.dtype, held.tolist()) == (labels.dtype, [value])

    @pytest.mark.parametrize("kind", ["datetime64", "timedelta64"])
    @pytest.mark.parametrize(
        "ticks, unit, mean",
        [
            ([0, 1, 2, 3], "s", 1_500_000_000),
            ([-2, -1], "s", -1_500_000_000),
            ([0, 1, 3], "us", 1333),
            ([0, 1, 2], "s", None),
            ([0, 1, 2], "ms", None),
            (range(1_704_067_200_000_000, 1_704_067_200_000_003), "us", None),
        ],
    )
    def test_the_mean_of_coarse_times(self, kind, ticks, unit, mean):
        """Is in nanoseconds where it lies between two of their ticks, and one
        of them else.
        """
        labels = np.array(ticks, f"{kind}[{unit}]")
        patch = _patch((2, len(ticks))).update_coords(time=labels)
        got = RUST.integrate(patch, "time", definite=True)["coords"]
        expected = np.array([mean], f"{kind}[ns]") if mean else labels[1:2]
        assert got["time"]["values"].dtype == expected.dtype
        np.testing.assert_array_equal(got["time"]["values"], expected)
        assert got["pre_integrate_time_max"]["values"].dtype == labels.dtype

    def test_the_mean_of_many_coarse_times(self):
        """Is their tick, which a sum in float64 misses."""
        times = np.datetime64("2024-01-01", "us") + np.arange(101)
        patch = _patch((2, 101)).update_coords(time=times)
        got = RUST.integrate(patch, "time", definite=True)["coords"]["time"]
        np.testing.assert_array_equal(got["values"], times[50:51])

    def test_whole_labels(self):
        """Their mean over more than numpy sums at a time."""
        patch = _patch((2, 10_000))
        for dtype in ("int64", "uint64", "int16"):
            first = 10**16 if dtype.endswith("64") else -5000
            labels = first + np.arange(10_000, dtype=dtype)
            held = patch.update_coords(time=labels.astype(dtype))
            _exact(_called("integrate", "time", definite=True), held)

    @pytest.mark.parametrize(
        "start, dtype",
        [(0, "int64"), (2**53, "int64"), (2**62, "int64"), (2**63, "uint64")],
    )
    def test_uneven_whole_labels(self, start, dtype):
        """Lie as far apart as they do, where float64 holds no whole numbers
        as large (docs/deviations.md, DASDAE/dasrust#121).
        """
        labels = np.array([start + k for k in (1, 2, 4)], dtype)
        patch = _patch((2, 3)).new(data=np.array([[1.0, 1, 1], [2, 4, 8]]))
        patch = patch.update_coords(time=labels)
        area = RUST.integrate(patch, "time", definite=False)["data"]
        np.testing.assert_array_equal(area, [[0, 1, 3], [0, 3, 15]])
        area = RUST.integrate(patch, "time", definite=True)["data"]
        np.testing.assert_array_equal(area, [[3], [15]])
        slope = RUST.differentiate(patch, "time")["data"]
        np.testing.assert_allclose(slope, [[0] * 3, [2] * 3], atol=1e-15)

    def test_fine_labels(self):
        """Uneven times a nanosecond is too coarse for."""
        patch = _patch((2, 4))
        for unit in ("ps", "ns", "us", "s", "h"):
            labels = np.array([0, 2, 5, 9], f"datetime64[{unit}]")
            held = patch.update_coords(time=labels)
            _exact(_called("integrate", "time"), held)
            _exact(_called("differentiate", "time"), held)

    @pytest.mark.parametrize("units", UNITS)
    @pytest.mark.parametrize("dim", ["time", "distance", None])
    def test_units(self, units, dim):
        """The data units over the dimension's, and times them."""
        patch = _patch((4, 30)).update_attrs(data_units=units)
        for along in ("m", "100 m"):
            held = patch.set_units(time="s", distance=along)
            _exact(_called("differentiate", dim), held)
            _exact(_called("integrate", dim), held)

    @pytest.mark.parametrize("kind", KINDS)
    @pytest.mark.parametrize("dim", ["time", "distance", None])
    def test_data_types(self, kind, dim):
        """A derivative's or an integral's name, where it has one."""
        patch = _patch((4, 30)).update_attrs(data_type=kind)
        _exact(_called("differentiate", dim), patch)
        _exact(_called("integrate", dim), patch)

    @pytest.mark.parametrize("definite", [True, False])
    def test_shapes(self, definite):
        """Lanes of one sample, and none."""
        for shape in ((4, 1), (4, 2), (0, 30), (4, 8193), (2, 70000)):
            patch = _patch(shape)
            _exact(_called("integrate", "time", definite=definite), patch)

    @pytest.mark.parametrize(
        "call",
        [
            _called("differentiate", "distance"),
            _called("integrate", "distance"),
            _called("taper", distance=0.1),
            _called("interpolate", distance=None),
        ],
    )
    def test_text_labels(self, call):
        """Text is not read as numbers (docs/deviations.md)."""
        patch = _patch().update_coords(distance=np.array(["0", "1", "2"]))
        with pytest.raises(
            TypeError, match=r"^Coordinate 'distance' holds no numbers\.$"
        ):
            call(RUST, patch)

    @pytest.mark.parametrize("n", [3, 8])
    def test_too_few_samples(self, n):
        """Each of the step takes three, which the error says of even labels
        and of others.
        """
        patch = _patch((4, n))
        said = f"time has {n} samples, and differentiate needs at least 9"
        for held in (patch, _uneven(patch)):
            with pytest.raises(ValueError, match=said):
                RUST.differentiate(held, "time", step=3)


class TestDecimate:
    """`decimate`, by either filter against aliasing and by none."""

    @pytest.mark.parametrize("factor", [2, 3, 10, 25])
    def test_scipys_designs(self, factor):
        """The sections of scipy's Chebyshev low pass, and its weights."""
        expected = cheby1(8, 0.05, 0.8 / factor, output="sos")
        sections = np.insert(np.array(RUST.chebyshev(8, 0.05, 0.8 / factor)), 3, 1, 1)
        np.testing.assert_allclose(sections[0, :3], expected[0, :3], rtol=1e-11, atol=0)
        np.testing.assert_allclose(sections[1:], expected[1:], rtol=0, atol=1e-13)
        np.testing.assert_allclose(sections[0, 3:], expected[0, 3:], rtol=0, atol=1e-13)
        weights = firwin(20 * factor + 1, 1 / factor, window="hamming")
        got = RUST.windowed_sinc(10 * factor, 1 / factor)
        np.testing.assert_allclose(got, weights, rtol=0, atol=1e-15)

    @pytest.mark.parametrize("at", [0, 50, 101, 399])
    def test_a_missing_sample_reaches_its_weights(self, at):
        """One of the samples scipy makes NaN reads it by a weight of zero,
        which pads its filter (docs/deviations.md).
        """
        patch = _with(_patch((1, 400)), ((0, at), np.nan))
        got = RUST.decimate(patch, filter_type="fir", time=4)["data"][0]
        expected = np.asarray(patch.decimate(filter_type="fir", time=4).data)[0]
        read = np.abs(np.arange(0, 400, 4) - at) <= 40
        np.testing.assert_array_equal(np.isnan(got), read)
        assert np.isnan(expected)[read].all()
        assert np.isnan(expected).sum() <= read.sum() + 1
        held = ~np.isnan(expected)
        np.testing.assert_allclose(got[held], expected[held], rtol=0, atol=1e-9)

    @pytest.mark.parametrize("filter_type", ["iir", "fir"])
    @pytest.mark.parametrize("factor", [4, 10, 100])
    def test_single_samples_are_filtered_in_float64(self, factor, filter_type):
        """Those of an offset far over the signal too, which a filter in
        float32 would lose it under.
        """
        noise = np.random.default_rng(1).normal(1000, 1, (1, 50_000))
        patch = _patch((1, 50_000)).new(data=noise.astype("float32"))
        call = _called("decimate", filter_type=filter_type, time=factor)
        got, expected = call(RUST, patch)["data"], np.asarray(call(None, patch).data)
        assert got.dtype == expected.dtype == np.float32
        np.testing.assert_allclose(got, expected, rtol=1e-7, atol=0)

    def test_a_factor_past_an_index(self):
        """Refused, and not read as a negative one."""
        with pytest.raises(OverflowError, match="too large"):
            RUST.decimate(_patch(), filter_type=None, time=2**63)


class TestUnitsOfNewLabels:
    """`interpolate` and `resample` give labels in the units of those they
    replace (DASDAE/dasrust#28).
    """

    @pytest.mark.parametrize("units", ["m", "10 ft", None])
    @pytest.mark.parametrize(
        "name, given",
        [
            ("interpolate", {"distance": None}),
            ("interpolate", {"distance": np.array([1.0, 2.5, 9.0])}),
            ("interpolate", {"distance": np.array([4])}),
            ("resample", {"distance": 1.0}),
            ("resample", {"distance": 1.3}),
            ("resample", {"distance": 5, "samples": True}),
        ],
    )
    def test_kept(self, name, given, units):
        """By each way to the labels, and the other dimension's too."""
        patch = _patch((60, 40)).set_units(distance=units)
        got = getattr(RUST, name)(patch, **given)["coords"]
        python = getattr(patch, name)(**given)
        for dim in patch.dims:
            assert got[dim]["units"] == patch.get_coord(dim).units
            assert got[dim]["units"] == python.get_coord(dim).units

    @pytest.mark.parametrize("dtype", ["M8[ns]", "m8[ns]", "M8[ms]", "m8[s]"])
    @pytest.mark.parametrize("given", [[0.25, 1, 2.5], [0, 1, 3], [2]])
    def test_numbers_given_for_times(self, given, dtype):
        """Are seconds, since 1970 where the labels are dates."""
        patch = _patch((4, 40)).update_attrs(data_units="m")
        patch = patch.update_coords(time=np.arange(40).astype("m8[s]").astype(dtype))
        call = _called("interpolate", time=np.array(given))
        _exact(call, patch)
        got = call(RUST, patch)
        assert q(got["coords"]["time"]["units"]) == q("s")
        area = RUST.integrate(_taken_up(got), "time", definite=True)
        assert q(area["attrs"]["data_units"]) == q("m s")

    @pytest.mark.parametrize("number", [np.nan, np.inf, -np.inf])
    def test_no_time(self, number):
        """What is no number of seconds is refused as in dascore."""
        call = _called("interpolate", time=np.array([1.0, number]))
        rust, python = _both(call, _patch((4, 40)))
        _refused_alike(rust, python)
        assert isinstance(rust.error, ParameterError)

    def test_what_follows(self):
        """An integral along the new labels has their units, and a limit with
        units is taken: 0.05 per metre whichever way it is written.
        """
        patch = _patch((60, 40)).update_attrs(data_units="1/s")
        made = _taken_up(RUST.resample(patch, distance=4.0))
        area = RUST.integrate(made, "distance")["attrs"]["data_units"]
        assert q(area) == q("m/s")
        by_length = RUST.pass_filter(made, distance=(20 * q("m"), None))["data"]
        by_number = RUST.pass_filter(made, distance=(None, 0.05))["data"]
        np.testing.assert_array_equal(by_length, by_number)


class TestInterpolate:
    """`interpolate`, linear, bit for bit."""

    TIME = np.datetime64("2023-01-01", "ns")

    @pytest.mark.parametrize("step", [10_000_000, 1_000_000, 100_000, 1_000])
    def test_the_samples_at_their_own_times(self, step):
        """Are the samples, and halfway the mean of the two beside, in 2023
        and for any rate.
        """
        data = np.random.default_rng(2).normal(size=(1, 5000))
        patch = _patch((1, 5000)).new(data=data).update_coords(time=_time(5000, step))
        times = np.array(patch.get_array("time"))
        got = RUST.interpolate(patch, time=times)["data"]
        np.testing.assert_array_equal(got, data)
        middle = times[:-1] + np.timedelta64(step // 2, "ns")
        got = RUST.interpolate(patch, time=middle)["data"]
        mean = (data[:, 1:] + data[:, :-1]) / 2
        np.testing.assert_allclose(got, mean, rtol=0, atol=1e-14)
        _exact(_called("interpolate", time=middle), patch)

    @pytest.mark.parametrize("count", [0, 1, 2, 3, 10, 11, 300])
    def test_the_history_shows_positions_as_numpy_prints_them(self, count):
        """Times, floats far apart and near, and whole numbers."""
        rng = np.random.default_rng(count)
        steps = np.cumsum(rng.integers(1, 10**8, count))
        _exact(_called("interpolate", time=self.TIME + steps), _patch())
        spans = _patch((6, 5)).update_coords(distance=np.arange(6).astype("m8[s]"))
        between = steps.astype("m8[ns]")
        _exact(_called("interpolate", distance=between), spans)
        for scale in (1, 1e-6, 1e9):
            labels = np.sort(rng.uniform(-1, 1, count)) * scale
            _exact(_called("interpolate", distance=labels), _patch((6, 5)))
        _exact(_called("interpolate", distance=np.arange(count) - 2), _patch((6, 5)))

    def test_refusals(self):
        """Another dimension as dascore refuses it; labels twice or alone,
        which scipy divides by zero for, and positions not finite
        (docs/deviations.md).
        """
        rust, python = _both(_called("interpolate", tim=np.array([1.5])), _patch())
        assert isinstance(python.error, dasrust.exceptions.ParameterError)
        _refused_alike(rust, python)
        repeated = _patch((3, 5)).update_coords(distance=np.array([0.0, 1.0, 1.0]))
        half = np.array([0.5])
        for patch, positions in (
            (repeated, half),
            (_patch((1, 5)), half),
            (_patch((3, 5)), np.array([0.5, np.nan])),
            (_patch((3, 5)), np.array([np.nan, np.nan])),
        ):
            with pytest.raises(
                dasrust.exceptions.ParameterError, match="two or more labels"
            ):
                RUST.interpolate(patch, distance=positions)

    def test_single_labels(self):
        """float32 labels are reckoned with in float64 (docs/deviations.md)."""
        labels = np.array([0, 1, 7, 9, 12], "float32")
        patch = _patch((3, 5), "float32").update_coords(
            time=labels, rider=("time", labels / 3)
        )
        call = _called("interpolate", time=np.array([0.3, 2.7, 8.0]))
        got, expected = call(RUST, patch), call(None, patch)
        data = np.asarray(expected.data)
        assert got["data"].dtype == data.dtype == np.float32
        np.testing.assert_allclose(got["data"], data, rtol=0, atol=2e-4)


def _resampled(call, patch):
    """float32 samples are transformed in float32."""
    _check(call, patch, single=2e-6)


# A script run in a process of its own, as it lowers the memory that may be
# had: four samples resampled to hundreds of millions.
SHORT_OF_MEMORY = """
import resource

import numpy as np

import dasrust
from dasrust import _engine

start = np.datetime64("2023-01-01", "ns")
for first, step in ((start, np.timedelta64(10**12, "ns")), (0.0, 1.0)):
    time = dasrust.get_coord(start=first, step=step, shape=(4,))
    patch = dasrust.Patch(data=np.ones(4), coords={"time": time}, dims=("time",))
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, resource.RLIM_INFINITY))
    try:
        _engine._rust_api.resample(patch, time=300_000_000, samples=True)
    except MemoryError as error:
        print(error)
"""


# Likewise: the lags of one source, as large as the spectra they are made of,
# transforms longer than fit, and what transforms of one long trace work in.
NO_ROOM_FOR_TWO = """
import resource

import numpy as np

import dasrust
from dasrust import _engine

rust = _engine._rust_api


def noise(traces, n):
    data = np.random.default_rng(0).normal(size=(traces, n))
    coords = {"distance": np.arange(float(traces)), "time": np.arange(float(n))}
    return dasrust.Patch(data=data, coords=coords, dims=("distance", "time"))


def held():
    with open("/proc/self/statm") as file:
        return int(file.read().split()[0]) * resource.getpagesize()


many, long, longer = noise(60_000, 1000), noise(1, 10**6), noise(1, 2**23)
rust.correlate(noise(80, 1000), distance=None)
for room, call in (
    (1_300_000_000, lambda: rust.correlate(many, distance=0, samples=True)),
    (1_300_000_000, lambda: rust.stft(long, time=8, samples=True, nfft=150_000_000)),
    (200_000_000, lambda: rust.whiten(longer, time=None)),
    (200_000_000, lambda: rust.correlate(longer, distance=0, samples=True, max_lag=0)),
):
    resource.setrlimit(resource.RLIMIT_AS, (held() + room, resource.RLIM_INFINITY))
    try:
        call()
    except MemoryError as error:
        print(error)
"""


# Likewise: an image of few velocities, of spectra larger than it and as large
# as what they are gathered in.
NO_ROOM_FOR_SPECTRA = """
import resource

import numpy as np

import dasrust
from dasrust import _engine

rust = _engine._rust_api
coords = {
    "distance": np.arange(40.0),
    "time": np.arange(100) * np.timedelta64(10**7, "ns"),
}
data = np.random.default_rng(0).normal(size=(40, 100))
patch = dasrust.Patch(data=data, coords=coords, dims=("distance", "time"))
rust.dispersion_phase_shift(patch, np.array([100.0, 200.0]))
with open("/proc/self/statm") as file:
    held = int(file.read().split()[0]) * resource.getpagesize()
for room in range(16, 160, 8):
    limit = held + (room << 20)
    resource.setrlimit(resource.RLIMIT_AS, (limit, resource.RLIM_INFINITY))
    try:
        rust.dispersion_phase_shift(
            patch, np.array([100.0, 200.0]), approx_resolution=100 / 131072
        )
    except MemoryError as error:
        assert "fit in memory" in str(error)
        print("refused")
    else:
        print("made")
"""


class TestResample:
    """`resample` by a period, a frequency and a number of samples, float32
    samples transformed in float32 along any axis.
    """

    @pytest.mark.parametrize(
        "kwargs",
        [
            *({"time": x} for x in (0.02, 0.013, 0.0071, 0.012312312)),
            *({"time": x * q("Hz")} for x in (33.0, 30, 0.4)),
            *({"time": n, "samples": True} for n in (1, 150, 801)),
        ],
    )
    @pytest.mark.parametrize("dtype", FLOATS)
    def test_times(self, kwargs, dtype):
        """Periods, and steps, of no whole nanosecond or between two numbers
        of samples.
        """
        patch = _patch((60, 400), dtype)
        for held in (patch, _transposed(patch)):
            _resampled(_called("resample", **kwargs), held)
        for rate in (300, 1024):
            start = np.datetime64("2023-01-01", "ns")
            times = dasrust.get_coord(start=start, step=(1, rate), shape=(400,))
            _resampled(_called("resample", **kwargs), patch.update_coords(time=times))

    def test_whole_nanoseconds(self):
        """A period of so many is that, however near a simpler fraction is."""
        ticks = [16_666_667, 6_666_667, 3_333_333, 16_147_087]
        ticks += np.random.default_rng(0).integers(10**6, 10**8, 60).tolist()
        for period in ticks:
            _resampled(_called("resample", time=period / 1e9), _patch((2, 100)))

    def test_whole_labels(self):
        """Lie where the length of the record, divided once, puts them."""
        for step in (1, 3, 10):
            for length in (2, 7, 30):
                labels = 7 + step * np.arange(length)
                patch = _patch((2, length)).update_coords(time=labels)
                for count in (1, 3, 11, 29):
                    _resampled(_called("resample", time=count, samples=True), patch)
                for period in (0.15, 0.7, 3.3):
                    if round(length * step / period):
                        _resampled(_called("resample", time=period), patch)

    @pytest.mark.parametrize("rate", [300, 1024])
    def test_the_period_shown(self, rate):
        """Is that of the labels, not one a fraction of a nanosecond off."""
        start = np.datetime64("2023-01-01", "ns")
        times = dasrust.get_coord(start=start, step=(1, rate), shape=(100_000,))
        noise = np.random.default_rng(0).uniform(-1, 1, 100_000)
        patch = dasrust.Patch(data=noise, coords={"time": times}, dims=("time",))
        call = _called("resample", time=float(times.step / np.timedelta64(1, "s")))
        _resampled(call, patch)
        labels = call(RUST, patch)["coords"]["time"]["values"]
        np.testing.assert_array_equal(labels, times.values)

    @pytest.mark.parametrize(
        "rate, seconds, kwargs, count, step",
        [
            (1024, 3600, {"time": 512 * q("Hz")}, 1_843_200, Fraction(10**9, 512)),
            (1024, 3600, {"time": 1_843_200, "samples": True}, 1_843_200, None),
            (1024, 3600, {"time": 0.01}, 360_000, Fraction(10**7)),
            (300, 3600, {"time": 0.01}, 360_000, Fraction(10**7)),
            (100, 3600, {"time": 30 * q("Hz")}, 108_000, Fraction(10**9, 30)),
            (100, 3600, {"time": 200 * q("Hz")}, 720_000, Fraction(10**9, 200)),
            (204800, 5, {"time": 102.4 * q("kHz")}, 512_000, Fraction(10**9, 102400)),
        ],
    )
    def test_long_records(self, rate, seconds, kwargs, count, step):
        """A signal of whole periods over the record is the signal at every
        new label.
        """
        length = rate * seconds
        times = dasrust.get_coord(
            start=np.datetime64("2023-01-01", "ns"), step=(1, rate), shape=(length,)
        )
        signal = np.sin(2 * np.pi * 10 * np.arange(length) / rate)
        patch = dasrust.Patch(data=signal, coords={"time": times}, dims=("time",))
        got = RUST.resample(patch, **kwargs)
        step = step or Fraction(10**9, 512)
        ticks = np.arange(count) * step.numerator // step.denominator
        labels = got["coords"]["time"]["values"]
        np.testing.assert_array_equal((labels - labels[0]).astype("int64"), ticks)
        assert labels[0] == np.datetime64("2023-01-01", "ns")
        expected = np.sin(2 * np.pi * 10 * (ticks / 1e9))
        # a label is cut to its nanosecond
        np.testing.assert_allclose(got["data"], expected, rtol=0, atol=1e-7)

    @pytest.mark.parametrize("length", [50_001, 99_999, 100_001, 360_001])
    @pytest.mark.parametrize("period", [20_000_000, 13_000_000])
    def test_the_period_asked_for(self, length, period):
        """Is that of a long record too."""
        seconds = length / 100
        cycles = round(seconds)
        signal = np.sin(2 * np.pi * cycles * np.arange(length) / length)
        patch = _patch((length,), dims=("time",)).new(data=signal)
        got = RUST.resample(patch, time=period / 1e9)
        labels = got["coords"]["time"]["values"]
        ticks = (labels - labels[0]).astype("int64")
        num = round(Fraction(length * 10_000_000, period))
        last = Fraction((num - 1) * length * 10_000_000, num)
        np.testing.assert_array_equal(ticks, np.arange(-(last // -period)) * period)
        even = np.arange(num) * (seconds / num)
        made = np.sin(2 * np.pi * cycles * np.arange(num) / num)
        expected = np.interp(ticks / 1e9, even, made)
        # a label is cut to its nanosecond
        np.testing.assert_allclose(got["data"], expected, rtol=0, atol=1e-8)
        python = patch.resample(time=period / 1e9).get_array("time")
        np.testing.assert_array_equal(labels, python)

    def test_a_fine_period(self):
        """Keeps its part of a nanosecond (docs/deviations.md)."""
        patch = _patch((6000,), dims=("time",))
        labels = RUST.resample(patch, time=1 / 6_000)["coords"]["time"]["values"]
        ticks = (labels - labels[0]).astype("int64")
        np.testing.assert_array_equal(ticks, np.arange(360_000) * 10**6 // 6)
        times = _time(4, step=1000)
        patch = _patch((4,), dims=("time",)).update_coords(time=times)
        labels = RUST.resample(patch, time=1 / 6_000_000)["coords"]["time"]["values"]
        ticks = (labels - labels[0]).astype("int64")
        np.testing.assert_array_equal(ticks, np.arange(24) * 1000 // 6)

    @pytest.mark.parametrize("period", [1e-9, 1e-200])
    def test_more_samples_than_fit(self, period):
        """Refused, not attempted."""
        patch = _patch((4, 400)).update_coords(time=np.arange(400) * 1e9)
        with pytest.raises(MemoryError, match="do not fit in memory"):
            RUST.resample(patch, time=period)

    @pytest.mark.skipif(sys.platform != "linux", reason="limits a process's memory")
    def test_more_labels_than_fit(self):
        """Refused where the samples alone would fit."""
        done = subprocess.run(
            [sys.executable, "-c", SHORT_OF_MEMORY], capture_output=True, text=True
        )
        assert done.returncode == 0, done.stderr
        assert done.stdout.count("do not fit in memory") == 2

    def test_one_sample(self):
        """Is resampled by the step it states, and numbers without one not."""
        for period in (0.013, 0.005, 0.003):
            _resampled(_called("resample", time=period), _patch((4, 1)))
        call = _called("resample", distance=3.0)
        rust, python = _both(call, _patch((1, 4)))
        assert type(rust.error) is type(python.error) is IndexError

    @pytest.mark.parametrize("dtype", FLOATS)
    def test_not_finite(self, dtype):
        """A sample not finite leaves none of its lane finite, as with
        dascore, and makes it NaN (docs/deviations.md).
        """
        patch = _with(_patch((4, 400), dtype), ((1, 7), np.nan))
        _resampled(_called("resample", time=0.02), patch)
        infinite = _with(patch, ((2, 7), np.inf))
        for period in (0.013, 0.02):
            got = RUST.resample(infinite, time=period)["data"]
            expected = np.asarray(infinite.resample(time=period).data)
            assert not np.isfinite(expected[1:3]).any()
            assert np.isnan(got[1:3]).all()
            assert np.isfinite(got[[0, 3]]).all()

    @pytest.mark.parametrize("unit", ["s", "ms", "us"])
    def test_coarse_times(self, unit):
        """Stay in their unit where it holds the new labels, else are in
        nanoseconds.
        """
        labels = (np.arange(40) * 100).astype(f"datetime64[{unit}]")
        patch = _patch((3, 40)).update_coords(time=labels)
        for count in (1, 3, 13, 20, 77):
            _resampled(_called("resample", time=count, samples=True), patch)
        for tenths in (3, 17, 20, 500):
            period = np.timedelta64(10 * tenths, unit) / np.timedelta64(1, "s")
            _resampled(_called("resample", time=float(period)), patch)
        _resampled(_called("resample", time=float(period) / 25_000), patch)
        _exact(_called("interpolate", time=None), patch)
        times = (labels[:5] + np.timedelta64(37, unit)).astype("datetime64[ns]")
        _exact(_called("interpolate", time=times), patch)

    def test_single_labels(self):
        """float32 labels, whose period numpy counts in float32."""
        labels = np.arange(5, dtype="float32") * np.float32(0.1)
        patch = _patch((3, 5)).update_coords(time=labels)
        for to in (0.2, 0.13, 0.04):
            _resampled(_called("resample", time=to), patch)
        _resampled(_called("resample", time=3, samples=True), patch)

    def test_coordinates(self):
        """What rides the dimension is left out, and whole numbers become
        floats.
        """
        _resampled(_called("resample", time=0.02), _riding(_patch()))
        patch = _patch((60, 5), dims=("shot", "distance"))
        for to in (2, 3, 1.7, 0.4, 100):
            _resampled(_called("resample", shot=to), patch)
        _resampled(_called("resample", shot=70, samples=True), patch)

    @pytest.mark.parametrize("sign", [1, -1])
    @pytest.mark.parametrize("to", [0.02, 0.013, 1 / 450])
    def test_falling_labels(self, to, sign):
        """Give the samples of the rising ones, last first. A period is a
        size, whatever its sign.
        """
        falling = _patch().update_coords(time=_time(400, -10_000_000))
        got = RUST.resample(falling, time=sign * to)
        rising = RUST.resample(_patch(), time=-sign * to)
        # each label is cut down to its nanosecond, noise to 1000 between two
        np.testing.assert_allclose(got["data"], rising["data"], rtol=0, atol=1e-3)
        times, start = (x["coords"]["time"]["values"] for x in (got, rising))
        back = (start - start[0]).astype("int64")
        np.testing.assert_allclose((times[0] - times).astype("int64"), back, atol=1)
        numbers = _patch((6, 3)).update_coords(distance=np.arange(6)[::-1])
        _resampled(_called("resample", distance=sign * 1.3), numbers)


def _labelled(**labels):
    """Four traces of noise along a dimension of these labels."""
    ((dim, held),) = labels.items()
    data = np.random.default_rng(0).uniform(-1000, 1000, (4, len(held)))
    coords = {"distance": np.arange(4) * 2.0, dim: held}
    return dasrust.Patch(data=data, coords=coords, dims=("distance", dim))


def _third(n):
    """Times a third of a hundredth of a second apart, no whole nanoseconds."""
    start = np.datetime64("2023-01-01", "ns")
    return dasrust.get_coord(start=start, step=(1, 300), shape=(n,))


NOISE = _patch((7, 97)).update_attrs(data_type="velocity", data_units="m/s")
# what every call of CALLS is compared on, a lone time dimension and lanes
# of none and one sample among them
PATCHES = {
    **{dtype: _patch((7, 400), dtype) for dtype in (*FLOATS, *INTS)},
    "attrs": NOISE,
    "transposed": _transposed(NOISE),
    "float32 transposed": _transposed(_patch((7, 97), "float32")),
    "int16 transposed": _transposed(_patch((7, 97), "int16")),
    # long enough to filter along either
    "channels": _patch((60, 400)),
    "float32 channels": _transposed(_patch((60, 400), "float32")),
    "missing": _holed(NOISE),
    "missing transposed": _transposed(_holed(NOISE)),
    "float32 missing": _holed(_patch((7, 97), "float32")),
    "missing (3, 1)": _with(_patch((3, 1)), ((0, 0), np.nan)),
    "missing (3, 2)": _with(_patch((3, 2)), ((0, 0), np.nan)),
    "missing and infinite": _with(_holed(NOISE), ((1, 5), np.inf)),
    "infinite": _with(NOISE, ((0, 5), np.inf), ((1, 7), -np.inf)),
    "flat": _with(NOISE, (0, 0), (np.s_[1, 10:60], 0)),
    "riders": _riding(NOISE),
    "distance riders": _riding(NOISE, "distance"),
    "uneven": _uneven(NOISE),
    "uneven distances": _uneven(NOISE, "distance"),
    "uneven missing": _uneven(_holed(NOISE)),
    "falling distances": NOISE.update_coords(distance=np.arange(7.0)[::-1] ** 2),
    "shuffled distances": NOISE.update_coords(distance=np.arange(7.0) * 3 % 7 + 0.5),
    "gap": _gapped(NOISE),
    "riders of a gap": _gapped(_riding(NOISE)),
    "shuffled": NOISE.update_coords(
        time=np.random.default_rng(0).permutation(np.array(NOISE.get_array("time")))
    ),
    "falling": _labelled(time=_time(17, -10_000_000)),
    "thirds": _labelled(time=_third(17)),
    "whole": _labelled(time=np.arange(17) * 3 - 5),
    "halves": _labelled(time=dasrust.get_coord(start=3, step=(5, 2), shape=(17,))),
    "tenths": _labelled(time=dasrust.get_coord(start=0.0, step=0.1, shape=(17,))),
    "float32 tenths": _labelled(time=np.arange(17, dtype="float32") * np.float32(0.1)),
    "coarse": _labelled(time=np.arange(17).astype("datetime64[m]")),
    "feet": NOISE.set_units(distance="ft", time="s"),
    "scaled": NOISE.update_attrs(data_units="10 m/s"),
    "celsius": NOISE.update_attrs(data_units="°C"),
    "decibels": NOISE.update_attrs(data_units="dB"),
    "no units": NOISE.update_attrs(data_units=None),
    "another dimension": _labelled(offset=np.arange(17.0)),
    **{
        str(shape): _patch(shape, dims=("shot", "distance", "time")[-len(shape) :])
        for shape in (
            *((40,), (1,), (1, 97), (3, 1), (3, 2), (3, 3)),
            *((0, 97), (3, 0), (3, 4, 18), (2, 1, 97), (2, 27)),
        )
    },
    "middle": _patch((2, 400, 3), dims=("shot", "time", "distance")),
}
PATCHES |= {
    "complex": NOISE.hilbert("time"),
    "complex64": PATCHES["float32"].hilbert("time"),
    "spectrum": NOISE.dft("time", real=True),
    "infinite spectrum": _with(NOISE.dft("time", real=True), ((1, 4), np.inf)),
    "spectra": _riding(NOISE).dft(("time", "distance")),
    "magnitudes": NOISE.dft("time", real=True).abs(),
    "amplitudes": NOISE.dft("time", real=True, output="AS"),
    "cut": NOISE.dft("time").select(ft_time=(1, 5), samples=True),
    "windows": _riding(NOISE).stft(time=16, samples=True),
    "float32 windows": PATCHES["float32 transposed"].stft(distance=0.3 * q("m") * 20),
    "holed windows": _with(NOISE.stft(time=5, samples=True), ((2, 1, 3), np.nan)),
    "abutting windows": NOISE.stft(time=0.1, overlap=None, taper_window="hamming"),
    "lost windows": NOISE.stft(time=9, samples=True, overlap=None),
    "windows transposed": NOISE.stft(time=9, samples=True, nfft=16).transpose(),
    "some windows": NOISE.stft(time=0.2, overlap=0.15).select(
        time=np.array([1, 2, 5, 9]), samples=True
    ),
    "falling windows": _labelled(time=_time(17, -10_000_000))
    .stft(time=5, samples=True)
    .sort_coords("time"),
    "low windows": NOISE.stft(time=12, samples=True).select(
        ft_time=(0, 4), samples=True
    ),
    "magnitudes of windows": _in_order(NOISE.stft(time=12, samples=True).abs()),
    "detrended windows": NOISE.stft(time=12, samples=True, detrend=True),
    "tiles": NOISE.stft(time=12, distance=4, samples=True),
    # a rider of time has no place to wait beside the spectrum
    "taken": NOISE.update_coords(
        x=("time", np.arange(97.0)), _time_associated_x=(None, np.arange(2.0))
    ),
}


def _same_transform(got, expected):
    """Within the bound docs/deviations.md gives of a transform, and NaN
    where dascore's is not finite, but for a sample nothing transformed.
    """
    finite = np.isfinite(expected)
    kept = ~finite & (got == expected)
    np.testing.assert_array_equal(np.isnan(got) | kept, ~finite)
    got, expected = np.where(finite, got, 0), np.where(finite, expected, 0)
    epsilon = np.finfo(expected.dtype).eps * np.log2(max(expected.size, 2))
    bound = 4 * epsilon * np.abs(expected).max(initial=0)
    for part in (np.real, np.imag):
        np.testing.assert_allclose(part(got), part(expected), rtol=0, atol=bound)


def _same_weighted(got, expected):
    """Where dascore's is a number: a sample NaN there by a weight of zero is
    none (docs/deviations.md), as
    `TestDecimate.test_a_missing_sample_reaches_its_weights` shows.
    """
    held = ~np.isnan(expected)
    _close(1e-10, 2e-7)(got[held], expected[held])


def _same_resampled(got, expected, bound=1e-12, single=2e-6):
    """A lane dascore leaves not finite is NaN (docs/deviations.md)."""
    finite = np.isfinite(expected)
    np.testing.assert_array_equal(np.isnan(got), ~finite)
    _close(bound, single)(got[finite], expected[finite])


def _transform_met(held, coords, before=None):
    """What a transform holds is dascore's but for what docs/deviations.md
    gives: frequencies and lags about zero hold it, what rode a padded
    dimension has no blanks after it, the edges of its cells among them, and
    the taper of the windows is the same on both halves. A transform there and
    back, of a patch that had the coordinates `before`, keeps them as they were.
    """
    before = {name: coord.data_id for name, coord in (before or {}).items()}
    for name in set(held) - set(coords):
        kept = held[name]["data_id"] == before.get(name) and name.startswith("time_")
        assert kept or re.fullmatch(r"_(.+)_associated_\1_(start|stop)", name)
        del held[name]
    for name, coord in coords.items():
        got, values = held[name], coord.values
        # an id says nothing of the float its labels are made in
        if (got["data_id"], repr(got["step"])) == (coord.data_id, repr(coord.step)):
            continue
        if name.startswith(("ft_", "lag_")):
            assert (got["values"] == 0).sum() == 1
            apart = 1e-9 * abs(coord.step)
            np.testing.assert_allclose(got["values"], values, rtol=0, atol=apart)
        elif "_associated_" in name and len(got["values"]) < len(values):
            numbers = got["values"].astype(values.dtype)
            np.testing.assert_array_equal(numbers, values[: len(numbers)])
            assert all(v != v or not v for v in values[len(numbers) :])
        elif got["data_id"] == before.get(name):
            # (which dascore pads and cuts again)
            np.testing.assert_array_equal(got["values"].astype(values.dtype), values)
        elif name.startswith("_tile_analysis_"):
            np.testing.assert_allclose(got["values"], values, rtol=0, atol=1e-15)
        else:
            continue
        got |= {"values": values, "data_id": coord.data_id, "step": coord.step}


DFT_NOTES = {
    *("_pre_dft_data_type", "_pre_dft_dims", "_dft_output", "_dft_padded"),
    "_dft_real_after",
}


def _taken_up(answer):
    """A patch of an answer of the Rust API, to call it on again."""
    coords = {}
    for name, held in answer["coords"].items():
        # labels tell their step but where there is one
        step = held["step"] if held["values"].size == 1 else None
        made = dasrust.get_coord(data=held["values"], units=held["units"], step=step)
        coords[name] = (held["dims"] or None, made)
    dims, attrs = answer["dims"], answer["attrs"]
    return dasrust.Patch(data=answer["data"], coords=coords, dims=dims, attrs=attrs)


def _same_ratio(got, expected):
    """Within the bounds of the means over the window reductions."""
    epsilon = np.finfo(expected.dtype).eps
    np.testing.assert_allclose(got, expected, rtol=64 * epsilon, atol=64 * epsilon)


def _same_whitened(got, expected):
    """Within rounding, which a bin much weaker than its trace raises, and
    NaN where dascore's is.
    """
    held = np.isfinite(expected)
    np.testing.assert_array_equal(np.isfinite(got), held)
    bound = {np.dtype("f8"): 1e-10, np.dtype("f4"): 2e-3}[expected.dtype]
    bound *= np.abs(expected[held]).max(initial=0)
    np.testing.assert_allclose(got[held], expected[held], rtol=0, atol=bound)


def _where_both(same):
    """The comparison of the samples both give."""

    def made(got, expected):
        both = np.isfinite(got) & np.isfinite(expected)
        same(*(np.where(both, held, np.nan) for held in (got, expected)))

    return made


def _same_image(got, expected):
    """Within the bound docs/deviations.md gives of an image, whose traces are
    transformed in float64: as a part of its largest value, NaN where
    dascore's is not finite.
    """
    finite = np.isfinite(expected)
    np.testing.assert_array_equal(np.isnan(got), ~finite)
    bound = 1e-13 if expected.dtype == np.float64 else 5e-7
    bound = bound * np.abs(expected[finite]).max(initial=0)
    np.testing.assert_allclose(got[finite], expected[finite], rtol=0, atol=bound)


def _of_lines(call):
    """A call for an image, its own attrs of the line, which dascore's has not
    (docs/deviations.md), left out.
    """

    def made(rust, patch):
        out = call(rust, patch)
        if rust is not None:
            for name in LINE:
                out["attrs"].pop(name, None)
        return out

    return made


def _of_floats(call):
    """A call of a filter on integers as float64, which the Rust API filters
    them in (docs/deviations.md, DASDAE/dasrust#24).
    """

    def made(rust, patch):
        if rust is None and patch.dtype.kind in "iu":
            floats = patch.new(data=np.asarray(patch.data).astype("float64"))
            patch = floats.update_attrs(data_id=patch.attrs.data_id)
        return call(rust, patch)

    return made


def _of_magnitudes(call):
    """A call on the magnitudes of a patch's samples, whose means are far
    from zero, to divide by.
    """

    def made(rust, patch):
        data = np.asarray(patch.data)
        if data.dtype.kind == "c":
            return call(rust, patch)
        patch = patch.new(data=np.where(np.isfinite(data), np.abs(data), data))
        return call(rust, patch.update_attrs(data_id="magnitudes"))

    return made


def _calls(name, same, *calls, of=None, **options):
    """Calls of one method, by what they say, with every mix of options; `of`
    wraps each.
    """
    for given in calls:
        for mix in itertools.product(*options.values()):
            kwargs = dict(zip(options, mix, strict=True))
            args = given if isinstance(given, list) else [given]
            if isinstance(given, dict):
                args, kwargs = [], given | kwargs
            shown = ", ".join(
                [*map(repr, args), *(f"{k}={v}" for k, v in kwargs.items())]
            )
            call = _called(name, *args, **kwargs)
            yield f"{name}({shown})", (of(call) if of else call, same)


def _decimated(*calls):
    """Calls of `decimate` through either filter."""
    for kind, same in (("iir", _close(1e-10, 3e-7)), ("fir", _same_weighted)):
        yield from _calls("decimate", same, *calls, of=_of_floats, filter_type=(kind,))


def _shown(change):
    """A change of a coordinate as the Rust API's history shows it: the
    coordinate as dascore shows an array of its labels, or where they are text,
    none, or of other than one axis, its class (docs/deviations.md).
    """
    if change is None:
        return None
    if isinstance(change, tuple):
        return change[0], _shown(change[1])
    if change.dtype.kind == "U":
        return "CoordString..."
    plain = change.ndim == 1 and not change._partial
    return change.values if plain else "NumericCoord..."


@patch_function()
def update_coords(patch, **kwargs):
    """A patch whose history ends with the call, as dascore spells one."""
    return patch.new()


def _updates(**changes):
    """Calls of `update_coords`, by what they change, each what a function of
    the patch gives, or None.
    """

    def updated(change):
        def call(rust, patch):
            given = change(patch)
            if rust is not None:
                return rust.update_coords(patch, **given)
            out = patch.update_coords(**given)
            called = update_coords(patch, **{k: _shown(v) for k, v in given.items()})
            return out.update_attrs(history=called.attrs.history)

        return call

    for shown, change in changes.items():
        yield (
            f"update_coords({shown})",
            (updated(change), np.testing.assert_array_equal),
        )


def _labels(values, units=None):
    return dasrust.get_coord(data=np.asarray(values), units=units)


def _numbered(dim):
    """A dimension's labels made the numbers of its samples."""
    return lambda patch: {dim: _labels(np.arange(patch.coord_shapes.get(dim, (5,))[0]))}


def _moved(dim, by):
    """A dimension's labels moved, which its cells follow."""

    def change(patch):
        held = patch.coords.coord_map.get(dim)
        if held is None or held.ndim != 1:
            return {dim: _labels([0.0, 1.0])}
        whole = np.timedelta64(by, "s") if held.dtype.kind in "mM" else by
        return {dim: _labels(held.values + whole, held.units)}

    return change


def _riders(patch):
    """Labels along each dimension, along all of them and along none."""
    out = {
        "run": (None, _labels([3, 1, 2])),
        "well": ((), _labels(np.array([2.1, 1.23], "float32") * 1e5, "m")),
        "grid": (patch.dims, _labels(np.zeros(patch.shape))),
    }
    for dim, n in zip(patch.dims, patch.shape, strict=True):
        out[f"{dim}_code"] = (
            dim,
            _labels([f"C{k}" for k in range(n)] or np.array([], "U1")),
        )
        out[f"{dim}_rank"] = (dim, _labels(np.arange(n)[::-1] ** 2 * 0.5, "m"))
    return out


BOTH = ("time", "distance")
DIMS = (*BOTH, ("time",), BOTH, BOTH[::-1], None, (), "tim")
NORMS = ("l1", "l2", "max", "bit")
NAN, INF = float("nan"), float("inf")
EXACT = np.testing.assert_array_equal
LINE = ("line_length", "line_spacing", "coherence")
FILTERED = {"of": _of_floats}
HZ, S, MS, M, FT, PERCENT = map(q, ("Hz", "s", "ms", "m", "ft", "percent"))
# one call or a few of each way a method goes, made on every patch
CALLS = dict(
    (
        *_calls(
            *("pass_filter", _close(1e-12)),
            *({"time": band} for band in ((None, 5), (2.5, None), (1, 10))),
            **FILTERED,
            corners=(2, 7),
            zerophase=(True, False),
        ),
        *_calls("pass_filter", _close(1e-12), {"distance": (0.02, 0.2)}, **FILTERED),
        *_calls(
            *("notch_filter", _close(1e-12), {"time": 12.0}, {"distance": 0.1}),
            {"distance": 0.1, "time": 12.0},
            **FILTERED,
            q=(0.5, 30),
        ),
        *_calls("demean", EXACT, *BOTH),
        *_calls("standardize", EXACT, *BOTH),
        *_calls("normalize", EXACT, *BOTH, norm=NORMS),
        *_calls("normalize", EXACT, "time", norm=NORMS[:3], window=(0.1, 3.99)),
        *_calls("normalize", EXACT, *BOTH, window=(5, 1201), samples=(True,)),
        *_calls("detrend", _fitted, *BOTH, type=("linear", "constant")),
        *_calls("taper", _close(1e-12), {"time": 0.1}, {"distance": (0.1, 5 * M)}),
        *_calls("differentiate", EXACT, *DIMS),
        *_calls("differentiate", EXACT, *BOTH, step=(0, 2, 7)),
        *_calls("integrate", EXACT, *DIMS, definite=(False, True)),
        *_decimated({"time": 3}, {"distance": 2}),
        *_calls("decimate", EXACT, *({dim: 3} for dim in BOTH), filter_type=(None,)),
        *_calls("interpolate", EXACT, {"distance": None}),
        *_calls("interpolate", EXACT, {"distance": np.array([-1, 0, 2.5, 12.0])}),
        *_calls(
            *("interpolate", EXACT, {"time": None}),
            {"time": _time(1).values + np.array([-30, 4, 101, 950, 9000], "m8[ms]")},
        ),
        *_calls("resample", _same_resampled, {"distance": 5.0}, {"distance": 1.3}),
        *_calls(
            *("resample", _same_resampled),
            *({"time": x} for x in (0.02, 0.013, 0.0071)),
        ),
        *_calls("resample", _same_resampled, {"distance": 5}, samples=(True,)),
        *_calls("hilbert", _same_transform, *BOTH),
        *_calls("envelope", _same_transform, *BOTH),
        *_calls(
            *("dft", _same_transform, *BOTH, BOTH, BOTH[::-1], None),
            real=(None, True, "time"),
            pad=(True, False),
        ),
        *_calls("idft", _same_transform, [], "time", "ft_time", BOTH, "offset"),
        *_calls(
            *("stalta", _same_ratio, {"time": (0.05, 0.5)}, {"distance": (2.0, 6)}),
            of=_of_magnitudes,
        ),
        *_calls(
            *("stft", _same_transform, {"time": 8}, {"time": 5}, {"distance": 3}),
            samples=(True,),
            overlap=(50 * PERCENT, None, 3),
        ),
        *_calls(
            "stft", _same_transform, {"time": 0.08}, {"distance": 6}, nfft=(None, 16)
        ),
        *_calls("istft", _same_transform, []),
        *_calls(
            *("correlate", _same_transform, {"distance": 1}, {"time": 3}),
            samples=(True,),
            normalize=(False, True),
        ),
        *_calls(
            *("correlate", _same_transform, {"distance": 2.0}, {"distance": None}),
            *({"time": _time(5).values[1::2]}, {"time": 0.01}),
            lag_dim=(None, "time", "distance"),
        ),
        *_calls("whiten", _same_whitened, {"time": None}),
        *_calls("whiten", _same_whitened, {"distance": None}, smooth_size=(0.1,)),
        *_calls(
            *("whiten", _same_whitened, {"time": (5.0, 10.0, 30.0, 40.0)}),
            {"time": (10.0, 30.0)},
            {"distance": (0.03, 0.09, 0.16, 0.22)},
            smooth_size=(0.04, 5.0),
        ),
        *_calls(
            *("whiten", _same_whitened, {"time": (5.0, 10.0, 30.0, 40.0)}),
            {"distance": None},
            smooth_size=(0.04, 5.0),
            water_level=(0.05,),
        ),
        *_calls(
            *("dispersion_phase_shift", _same_image, [np.array([90.0, 200, 3e3])]),
            approx_freq=(None, (5, 40.5)),
            normalize=("phase", None),
            of=_of_lines,
        ),
        *_updates(
            numbered_times=_numbered("time"),
            numbered_distances=_numbered("distance"),
            later=_moved("time", 1),
            farther=_moved("distance", 1),
            riders=_riders,
            fewer=lambda patch: {
                name: None for name in patch.coords.coord_map if name not in patch.dims
            },
            undimensioned=lambda patch: {patch.dims[0]: None},
        ),
    )
)
# what a call may be given, read or refused, made on a few
GIVEN = dict(
    (
        *_calls(
            *("pass_filter", _close(1e-12)),
            *({"time": band} for band in ((0.5, 45.0), (12.5, 37.5), (None, 0.5 * S))),
            *({"time": band} for band in ((NAN, 10.0), (1 * HZ, 10 * HZ))),
            *({"time": band} for band in ((0.1 * S, 1 * S), (20 * MS, None))),
            *({"time": (None, 0.01 * q("kHz"))}, {"time": (10 * HZ, NAN * HZ)}),
            *({"distance": (10 * FT, 60.0 * FT)}, {"distance": (0.1 * q("1/m"), None)}),
            {"distance": (30 * FT, 200 * FT)},
            *({"tim": (1, 10)}, {"shot": (1 * M, None)}),
            *({"time": band} for band in ((10, 1), (-1, 10), (1.5, 51.0), (0, 10))),
            *({"time": band} for band in ((50, 5), (0, 0), (50, 50), (5, 0))),
            *({"time": band} for band in ((None, 50.0), (NAN, None), (1, INF))),
            *({"time": band} for band in ((1 * HZ, 10 * q("kHz")), (1 * HZ, 10))),
            *({"time": band} for band in ((NAN, 10 * HZ), (NAN * HZ, 10))),
            *({"time": band} for band in ((NAN * HZ, None), (None, INF * q("0 Hz")))),
            {"time": (INF * q("0 Hz"), INF * q("0 Hz"))},
            *({"time": band} for band in ((1 * M, None), (q("1.0"), None))),
            *({"time": (0 * S, 1 * S)}, {"time": (15, 5 * S)}),
            **FILTERED,
        ),
        *_calls(
            *("pass_filter", _close(1e-12), {"time": (2.5, 20)}),
            **FILTERED,
            corners=(1, 3),
            zerophase=(True, False),
        ),
        # the last bits of so many sections' coefficients show
        *_calls(
            *("pass_filter", _close(1e-8), {"time": (2.5, 20)}),
            **FILTERED,
            corners=(40,),
        ),
        *_calls(
            *("notch_filter", _close(1e-12), {}, {"tim": 10.0}, {"tim": 1 * HZ}),
            *({"time": at} for at in (20 * HZ, 0.02 * q("kHz"), 50 * MS, 50.0, 50.1)),
            *({"time": at} for at in (-1.0, 0.0, 10 * M, q("10"), 0 * S)),
            *({"distance": 25.0 * FT}, {"distance": 0.1 * q("1/m"), "time": 5}),
            {"time": 0.0, "distance": 1.0},
            *({"tim": 10.0, "time": 10.0}, {"shot": 0.1 * q("1/m")}),
            **FILTERED,
            q=(2.0, 0.0),
        ),
        *(
            call
            for name in ("demean", "standardize", "normalize", "detrend")
            for call in _calls(name, EXACT, "tim")
        ),
        *_calls(
            *("normalize", EXACT, "time"),
            norm=NORMS,
            window=(0.1 * S, 20 * MS, 10 * PERCENT, 0, -1.0, 10.0, 4.0, 1 * M, q("1")),
        ),
        *_calls("normalize", EXACT, "distance", window=(0, 5 * FT)),
        *_calls(
            *("normalize", EXACT, "time"),
            norm=("l2", "max"),
            samples=(True,),
            window=(1, 3, 95, 97, 99, 4, 0, 5 * S, INF, NAN),
        ),
        *_calls("taper", _close(1e-12), {"time": 0.1}, window_type=TAPERS),
        *_calls(
            *("taper", _close(1e-12), {"tim": 0.1}),
            *({"time": x} for x in (0.05, 0.0, 0.5, 1.5, 0.7, -0.1, 0.2 * S, 30 * S)),
            *({"time": 0.333 * S}, {"distance": (0.1, 15 * M)}),
            *({"time": x} for x in ((0.1, 0.25), (0.1, None), (None, 0.1), (0.6, 0.6))),
            *({"time": x} for x in ((NAN, 0.1), (50 * MS, 0.2 * S), (0.1, 0.1 * S))),
            *({"time": x} for x in ((20 * PERCENT, 12 * PERCENT), q("1"), 3 * M)),
        ),
        *_calls("differentiate", EXACT, None, step=(2,)),
        *_calls("differentiate", EXACT, "time", (), step=(3, 20)),
        *_calls("differentiate", EXACT, "time", step=(6148914691236517206,)),
        *_decimated(
            *({"time": n} for n in (97, 399, 400, 1000, 1, 2, 5, 10, 0)), {"tim": 2}
        ),
        *_calls(
            *("decimate", EXACT, {"time": 1000}, {"time": 1}, {"time": 0}, {"tim": 2}),
            filter_type=(None,),
        ),
        *_calls(
            *("interpolate", EXACT, {"distance": np.arange(3) - 1}),
            *({"distance": np.array([], "float64")}, {"tim": np.array([1.5])}),
            {"distance": np.arange(5) + np.array([0, 1e-5, 0, -1e-5, 0])},
        ),
        *_calls(
            *("resample", _same_resampled),
            *({"time": x} for x in (0.005, 1, 50 * HZ, 20 * MS, 10 * M)),
            *({"time": x} for x in (0, -0.02, 1e9, 1e10, INF, NAN)),
        ),
        *_calls(
            *("resample", _same_resampled),
            *({"distance": x} for x in (3, 10 * FT, 0.1 * q("1/m"), 96.0)),
            *({"tim": 1}, {"shot": 0}, {"shot": 2 * M}),
        ),
        *_calls(
            *("resample", _same_resampled, {"time": 0}, {"time": -3}),
            *({"time": n} for n in (400, 800)),
            *({"distance": n} for n in (7, 17, 10.5)),
            samples=(True,),
        ),
        *_calls("hilbert", _same_transform, "tim"),
        *_calls("envelope", _same_transform, "tim"),
        *_calls(
            *("dft", _same_transform, "offset", "time_start", ("time", "time_start")),
            real=(None, True),
        ),
        *_calls(
            *("stalta", _same_ratio),
            *({"time": x} for x in ((0.013, 0.1), (0.5, 0.1), (0, 0.1), (0.1, 10.0))),
            *({"time": x} for x in ((50 * MS, 0.5 * S), (1 * PERCENT, 10 * PERCENT))),
            *({"distance": (1 * FT, 4 * M)}, {"tim": (1, 2)}),
            *({"time": x} for x in ((0.1 * S, 1), (0.1, 1 * S), (10 * PERCENT, 0.5))),
            of=_of_magnitudes,
        ),
        *_calls(
            *("stalta", _same_ratio),
            *({"time": x} for x in ((2, 11), (1, 3), (0, 3), (1, 401), (2.0, 3.0))),
            {"distance": (1, 4)},
            of=_of_magnitudes,
            samples=(True,),
        ),
        *_calls(
            *("stft", _same_transform, {"time": 0.04 * S}, {"time": 1}, {"time": 0}),
            *({"time": 500}, {"time": 8.0}, {"tim": 8}),
            samples=(True,),
            overlap=(50 * PERCENT, 0),
        ),
        *_calls(
            *("stft", _same_transform, {"time": 10 * PERCENT}, {"distance": 10 * FT}),
            nfft=(None, 16, 0.2 * S, 2, 16.0),
        ),
        *_calls(
            *("stft", _same_transform, {"time": 8}),
            samples=(True,),
            overlap=(0, 0.02 * S, 90 * PERCENT, 101 * PERCENT, -1, 8, 2.0),
            taper_window=("hann", "boxcar"),
        ),
        *_calls(
            *("correlate", _same_transform, {"shot": 0}, {"time": np.array([2, 0])}),
            *({"time": -1}, {"distance": 500}, {"distance": 1.0}, {"tim": 1}),
            {"distance": 3 * FT},
            {"distance": np.array([], "int64")},
            samples=(True,),
            normalize=(False, True),
        ),
        *_calls(
            *("correlate", _same_transform, {"distance": 2}, {"distance": 2 * M}),
            *({"distance": np.array([2.0, 4.0])}, {"distance": 5 * FT}),
            *({"distance": 2 * S}, {"offset": 3.0}),
            *({"time": 30 * PERCENT}, {"distance": 30 * PERCENT}),
            lag_dim=(None, "time"),
        ),
        *_calls(
            *("whiten", _same_whitened, {"time": None}, {"time": (5.0, 10.0, 20.0)}),
            *({"time": (5.0, 5.01, 30.0, 40.0)}, {"time": (30.0, 10.0)}, {"tim": None}),
            {"time": (-5.0, 10.0, 60.0, 90.0)},
            smooth_size=(None, 0, -1.0, 49.0, 51.0),
            water_level=(None, -0.1, 0.0, 1.0, 1.1),
        ),
        *_calls(
            *("dispersion_phase_shift", _same_image, [np.arange(200, 2000, 300)]),
            approx_resolution=(None, 0.5, 3, 0, -1.0),
            approx_freq=((10, 30.5), (0, 10), (10, 5), (10, 50), (20.0, 20.1)),
            of=_of_lines,
        ),
        *_calls(
            *("dispersion_phase_shift", _same_image, [np.array([100.0])]),
            *([np.array(v)] for v in ([3.0, 2.0], [2, 2], [0.0, 1.0], [-1, 5])),
            *({"phase_velocities": np.array([1, 2]), "time_dim": "tim"},),
            *({"phase_velocities": np.array([1, 2]), "distance_dim": "tim"},),
            source_distance=(None, 5, 3.3, 10 * FT, 5 * S),
            normalize=("phase", None),
            of=_of_lines,
        ),
        *_updates(
            several=lambda patch: _riders(patch) | _numbered("time")(patch),
            swapped=lambda patch: {
                dim: (patch.dims[::-1][at], _labels(np.arange(n)))
                for at, (dim, n) in enumerate(
                    zip(patch.dims, patch.shape[::-1], strict=True)
                )
            },
            dimensionless=lambda patch: {"run": (("offset",), _labels([1.0]))},
            unplaced=lambda patch: {"run": _labels([1.0])},
            short=lambda patch: {"run": ("time", _labels([1.0, 2.0]))},
            absent=lambda patch: {"run": None},
        ),
    )
)
FEW = (
    *("attrs", "float32", "int16", "transposed", "channels", "float32 channels"),
    *("missing", "infinite", "riders", "uneven", "falling", "whole", "coarse"),
    *("feet", "another dimension", "falling distances", "middle", "(0, 97)"),
    *("(3, 1)", "(3, 4, 18)", "(2, 27)"),
)
CASES = [*itertools.product(CALLS, PATCHES), *itertools.product(GIVEN, FEW)]


COMPLEX = [name for name, held in PATCHES.items() if held.dtype.kind == "c"]
WINDOWS = [
    name
    for name, held in PATCHES.items()
    if any(f"ft_{dim}" in held.dims for dim in held.dims)
]
EVERY = {call.split("(")[0] for call in CALLS}
CHANGE_UNITS = ("differentiate", "integrate", "stalta", "dft", "stft", "correlate")

UNEVEN = ("uneven", "uneven missing")


def _of(*names):
    """How the calls of these methods begin."""
    return tuple(f"{name}(" for name in names)


def _short(dim):
    """The patches of no two labels along a dimension."""
    held = {name: patch.coord_shapes.get(dim, (2,)) for name, patch in PATCHES.items()}
    return [name for name, (length, *_) in held.items() if length < 2]


# what the Rust API refuses in its own words, as what, in which calls, by how
# they begin, on what (docs/deviations.md)
LEAVES = (
    (
        "Data of complex",
        TypeError,
        _of(*EVERY - {"dft", "idft", "istft", "update_coords"}),
        COMPLEX,
    ),
    (
        *("dascore is needed", ValueError, _of(*CHANGE_UNITS, "whiten")),
        ["celsius", "decibels"],
    ),
    *(
        ("dascore is needed", ValueError, _of(name), patches)
        for name, patches in (
            ("correlate", [*COMPLEX, "magnitudes", "amplitudes"]),
            ("whiten", [*COMPLEX, "magnitudes", "amplitudes", *WINDOWS]),
            ("istft", ["tiles"]),
        )
    ),
    # of two faults the nearer one
    ("half of what its samples have", ParameterError, _of("idft"), WINDOWS),
    (
        *("finds no source", ValueError, "correlate(time=0.01"),
        ["tiles", "float32 windows"],
    ),
    ("already has a dimension", ParameterError, _of("dft", "idft", "stft"), WINDOWS),
    *(
        ("needs two or more labels", ParameterError, f"interpolate({dim}", _short(dim))
        for dim in BOTH
    ),
    *(
        (f"which has {len(held)}.", IndexError, f"resample({dim}", [name])
        for dim in BOTH
        for name in _short(dim)
        for held in [PATCHES[name].get_array(dim)]
    ),
    # of two faults the window's, where dascore names nfft's
    ("must hold 2 or more", ParameterError, "stft(time=10 %, nfft=16.0)", ["coarse"]),
    *(
        (words, kind, _of("dispersion_phase_shift"), patches)
        for words, kind, patches in (
            ("two or more samples", ParameterError, _short("time")),
            (
                "not evenly sampled",
                CoordError,
                [*UNEVEN, "shuffled", "gap", "riders of a gap", "some windows"],
            ),
        )
    ),
    ("not sorted", CoordError, "taper(time", ["shuffled"]),
    ("not sorted", CoordError, "taper(distance", ["shuffled distances"]),
)
# refused for what they are, not for what dascore makes of them first
# (docs/deviations.md)
REWORDED = {
    *itertools.product(["idft"], ["cut"]),
    *itertools.product(["istft"], ["cut", "detrended windows"]),
}
# given by the Rust API, which transforms no coordinates on the way, fits no
# samples a line, takes no step along no dimension and tapers nothing by a
# length of zero, where dascore fails in these words (docs/deviations.md)
GIVES = (
    ("correlate", ["taken"], "cannot be kept for the inverse"),
    ("correlate", ["magnitudes of windows"], "time would become ft_time"),
    ("whiten", ["(0, 97)", "(3, 0)"], "zero-size array to reduction operation"),
    ("taper(time=0.0)", PATCHES, "Total taper lengths exceed"),
    ("differentiate", PATCHES, "tuple index out of range"),
    ("detrend", ["(0, 97)", "(3, 0)"], "slice 0 emits lapack info"),
    ("detrend", ["(0, 97)", "(3, 0)"], "cannot reshape array of size 0"),
)


# whitened by one of the two alone: a trace of zeros by dascore, which makes it
# a spike, and one of a single number by the Rust API (docs/deviations.md)
BY_ONE = (
    ("whiten(time=None)", "flat"),
    ("whiten(distance=None, smooth_size=0.1)", "int8"),
)


TRANSFORMS = ("dft", "idft", "stft", "istft", "correlate", "whiten")
# whose answers along times in dascore, of `stft` the windows' edges, carry what
# it cuts off one, and along float32 labels what it rounds: compared with the
# exact ones, each in a test of its own (docs/deviations.md)
CUT = {
    *itertools.product(["pass_filter", "notch_filter", "stft"], ["thirds"]),
    ("interpolate", "float32 tenths"),
}


def _answers():
    """For each method a call, a patch, the answer by the method's definition,
    and the samples to compare: a fault dascore shares shows here alone. Two
    traces of 40 s at 100 Hz hold waves of 2 and 5 Hz of amplitude 3, or the
    sum of them and a ramp.
    """
    hertz, phases, slopes = np.array([[[2], [5]], [[0.3], [1.1]], [[0.5], [2]]])
    seconds, answers = np.arange(4000) / 100, {}

    def check(name, patch, expected, *args, part=slice(None), **kwargs):
        answers[name] = (_called(name, *args, **kwargs), patch, expected, part)

    def turns(at):
        return 2 * np.pi * hertz * at + phases

    waves = 3 * np.cos(turns(seconds))
    data = waves + 7 - slopes * seconds
    wave = _patch((2, 4000)).new(data=waves)
    both = wave.new(data=data)

    about, centred = data - data.mean(axis=1, keepdims=True), seconds - seconds.mean()
    line = (about @ centred)[:, None] / (centred @ centred) * centred
    check("detrend", both, about - line, "time")
    check("demean", both, about, "time")
    deviation = np.sqrt((about**2).mean(axis=1, keepdims=True))
    check("standardize", both, about / deviation, "time")
    size = np.sqrt((data**2).sum(axis=1, keepdims=True))
    check("normalize", both, data / size, "time")
    rise = np.sin(np.pi * np.arange(400) / 800) ** 2
    weights = np.concatenate((rise, np.ones(3200), rise[::-1]))
    check("taper", both, data * weights, time=0.1)

    # run forward and back a filter squares its gain and undoes its phase; the
    # bilinear transform takes a frequency as a tangent
    turn, warped = 2 * np.pi * hertz / 100, np.tan(np.pi * hertz / 100)
    settled = {"part": slice(1500, 2500)}
    gain = 1 / (1 + (warped / np.tan(np.pi * 4 / 100)) ** 8)
    check("pass_filter", wave, gain * waves, time=(None, 4.0), **settled)
    off = np.tan(np.pi * 4 / 2 / 100) * np.sin(turn)
    off = off / (np.cos(turn) - np.cos(2 * np.pi * 4 / 100))
    check("notch_filter", wave, waves / (1 + off**2), time=4.0, q=2.0, **settled)
    ripple = np.cos(8 * np.arccos(warped / np.tan(np.pi * 10 / 100)))
    made = waves / (1 + (10**0.005 - 1) * ripple**2)
    check("decimate", wave, made[:, ::4], time=4, part=slice(375, 625))

    slope = -300 * np.sin(turns(seconds)) * np.sin(turn)
    check("differentiate", wave, slope, "time", part=slice(1, -1))
    area = np.sin(turns(seconds)) - np.sin(phases)
    area = 0.015 / np.tan(turn / 2) * area
    check("integrate", wave, area, "time", definite=False)
    later = np.arange(1000) * 37 + 5
    times = wave.get_array("time")[0] + later * np.timedelta64(1, "ms")
    ramp = wave.new(data=data - waves)
    check("interpolate", ramp, 7 - slopes * later / 1000, time=times)
    fewer = 3 * np.cos(turns(np.arange(3200) / 80))
    check("resample", wave, fewer, time=3200, samples=True)

    check("hilbert", wave, 3 * np.exp(1j * turns(seconds)), "time")
    check("envelope", wave, np.full(waves.shape, 3.0), "time")
    short, long = (
        np.lib.stride_tricks.sliding_window_view(data**2, size, axis=1).mean(axis=-1)
        for size in (3, 9)
    )
    ratio = np.pad(short[:, 6:] / long, ((0, 0), (8, 0)))
    squares, part = wave.new(data=data**2), slice(8, None)
    check("stalta", squares, ratio, time=(3, 9), samples=True, part=part)
    lags = [np.correlate(trace, data[0], "full") for trace in data]
    lags = np.pad(lags, ((0, 0), (1, 0)))[..., None]
    check("correlate", both, lags, distance=0, samples=True)

    # a spectrum of ones, transformed back as one over the step
    bins = np.fft.rfft(data)
    white = np.fft.irfft(bins / np.abs(bins), 4000) / 0.01
    check("whiten", both, white, time=None)

    # each wave is one frequency of the 40 s, and of each second about its middle
    spectrum, windows = np.zeros((2, 2001), complex), np.zeros((2, 51, 81), complex)
    for trace, bin in enumerate(hertz[:, 0].astype(int)):
        spectrum[trace, 40 * bin] = 60 * np.exp(1j * phases[trace, 0])
        windows[trace, bin] = 1.5 * np.exp(1j * turns(np.arange(81) / 2)[trace])
    check("dft", wave, spectrum, "time", real=True, pad=False)
    check("idft", wave.dft("time", real=True, pad=False), waves)
    second = {"time": 100, "samples": True, "taper_window": "boxcar"}
    check("stft", wave, windows, part=slice(1, -1), **second)
    check("istft", wave.stft(**second), waves)
    # four traces, folded to a period of 4 s, the source between them
    places, velocities = np.abs(np.arange(4) * 2.0 - 3.5), np.array([80.0, 300.0])
    line = _patch((4, 1000), seed=8)
    bins = np.arange(8, 40) / 4
    spectra = line.data @ np.exp(-2j * np.pi * np.outer(np.arange(1000) / 100, bins))
    cycles = bins * places[:, None, None] / velocities[:, None]
    image = np.exp(2j * np.pi * cycles) * (spectra / np.abs(spectra))[:, None]
    asked = {"approx_resolution": 0.25, "approx_freq": (2, 10), "source_distance": 3.5}
    image = np.abs(image.mean(axis=0))
    check("dispersion_phase_shift", line, image, velocities, **asked)
    held = {"distance": _labels([0.0, 5.0])}
    check("update_coords", wave, waves, **held)
    return answers


ANSWERS = _answers()


class TestDispersion:
    """What `dispersion_phase_shift` has that dascore's has not, and what it
    refuses in its own words (docs/deviations.md).
    """

    SPEEDS = np.arange(100.0, 500.0, 5.0)

    def _image(self, patch, **kwargs):
        return RUST.dispersion_phase_shift(patch, self.SPEEDS, **kwargs)

    @pytest.fixture(scope="class")
    def passing(self):
        """A pulse that goes up the line at 200 m/s, and one of a third its
        size down it at 350 m/s.
        """
        times, places = np.arange(400) / 100, np.arange(24)[:, None] * 2.0
        ahead, back = times - 1 - places / 200, times - 1 - (46 - places) / 350
        pulses = [np.exp(-((late / 0.02) ** 2)) for late in (ahead, back)]
        return _patch((24, 400)).new(data=pulses[0] + pulses[1] / 3)

    def test_direction(self, passing):
        """A wave shows in the image of its own direction; that of both is
        their mean, and the call says which it was.
        """
        kwargs = {"approx_freq": (10, 30)}
        up, down, both = (
            self._image(passing, direction=direction, **kwargs)
            for direction in ("increasing", "decreasing", "both")
        )
        for image, speed in ((up, 200.0), (down, 350.0)):
            found = self.SPEEDS[np.argmax(image["data"].mean(axis=1))]
            assert abs(found - speed) <= 10
        np.testing.assert_allclose(
            both["data"], (up["data"] + down["data"]) / 2, rtol=0, atol=1e-14
        )
        turned = passing.update_coords(
            distance=-np.array(passing.get_array("distance"))
        )
        expected = turned.dispersion_phase_shift(self.SPEEDS, **kwargs)
        _same_image(down["data"], np.asarray(expected.data))
        dascores = passing.dispersion_phase_shift(self.SPEEDS, **kwargs)
        assert up["attrs"]["history"] == dascores.attrs.history
        assert up["attrs"]["data_id"] == dascores.attrs.data_id
        ids = {image["attrs"]["data_id"] for image in (up, down, both)}
        assert len(ids) == 3
        assert "direction='both'" in both["attrs"]["history"][-1]

    @pytest.mark.parametrize("direction", ["increasing", "decreasing", "both"])
    def test_falling_times(self, passing, direction):
        """Give the image of the rising ones, of waves of the same way."""
        falling = passing.sort_coords("time", reverse=True)
        given = {"approx_freq": (10, 30), "direction": direction}
        got, expected = (self._image(p, **given)["data"] for p in (falling, passing))
        np.testing.assert_allclose(got, expected, rtol=0, atol=1e-12)

    @pytest.mark.parametrize(
        "patch, kwargs, length, spacing",
        [
            (NOISE, {}, 12.0, 2.0),
            (PATCHES["feet"], {}, 12 * 0.3048, 2 * 0.3048),
            (PATCHES["falling distances"], {}, 36.0, 6.0),
            (PATCHES["shuffled distances"], {}, 6.0, 1.0),
            # the source amid the line: each place but one on either side
            (NOISE, {"source_distance": 6}, 6.0, 2.0),
            (NOISE.update_coords(distance=np.arange(7) * 0.1), {}, 0.6, 0.1),
            (PATCHES["(1, 97)"], {}, 0.0, None),
        ],
    )
    def test_the_line(self, patch, kwargs, length, spacing):
        """Its length and median spacing, in metres."""
        attrs = self._image(patch, **kwargs)["attrs"]
        assert attrs["line_length"] == pytest.approx(length)
        assert attrs.get("line_spacing") == pytest.approx(spacing)

    def test_sides_of_a_source(self):
        """Places as far from it but for rounding are no steps."""
        patch = _patch((21, 97)).update_coords(distance=np.arange(21) * 0.1)
        attrs = self._image(patch, source_distance=1.0)["attrs"]
        assert attrs["line_spacing"] == pytest.approx(0.1)

    def test_far_sides_of_a_source(self):
        """The rounding is that of the places, not of how far they are."""
        for kind, step in (("float64", 0.1), ("float32", 2.0)):
            labels = (5e5 + 0.1 + np.arange(21) * step).astype(kind)
            patch = _patch((21, 97)).update_coords(distance=labels)
            source = 5e5 + 0.1 + 10 * step
            attrs = self._image(patch, source_distance=source)["attrs"]
            assert attrs["line_spacing"] == pytest.approx(step, rel=0.03)

    @pytest.mark.parametrize("source", [23.1, 23.0, 0.5])
    def test_sides_that_do_not_mirror(self, source):
        """The spacing is that of the line, however its two sides lie about
        the source; the length is that of the distances from it.
        """
        patch = _patch((24, 97)).update_coords(distance=np.arange(24) * 2.0)
        attrs = self._image(patch, source_distance=source)["attrs"]
        assert attrs["line_spacing"] == 2.0
        far = np.abs(np.arange(24) * 2.0 - source)
        assert attrs["line_length"] == pytest.approx(np.ptp(far))

    def test_steps_float32_can_hold(self):
        """They are steps, however far from zero."""
        labels = 500_000 + np.arange(12, dtype="float32") / 8
        labels[-1] += 1
        patch = _patch((12, 97)).update_coords(distance=labels)
        assert self._image(patch)["attrs"]["line_spacing"] == 0.125

    def test_a_trace_far_off(self):
        """One far trace makes no roundings of the steps of the others."""
        patch = _patch((4, 97)).update_coords(distance=[0.0, 0.1, 0.2, 1000.0])
        assert self._image(patch)["attrs"]["line_spacing"] == pytest.approx(0.1)

    def test_no_spacing_of_the_patch(self):
        """A line of no spacing has none, also where the patch stated one."""
        patch = PATCHES["(1, 97)"].update_attrs(line_spacing=17.0, line_length=3.0)
        attrs = self._image(patch)["attrs"]
        assert "line_spacing" not in attrs
        assert attrs["line_length"] == 0

    @pytest.mark.parametrize("kind", ["int16", "float32", "float64"])
    @pytest.mark.parametrize("n", [400, 722, 1009])
    def test_constant_traces(self, kind, n):
        """They hold no wave, and the rounding of their spectra is none."""
        patch = _patch((4, n)).new(data=np.ones((4, n), kind))
        image = self._image(patch, approx_freq=(1, 40))["data"]
        assert not image.any()

    def test_where_the_line_starts(self, passing):
        """The image is that of a line from zero, for any frequencies."""
        far = passing.update_coords(distance=5e5 + passing.get_array("distance"))
        near, moved = self._image(passing), self._image(far)
        np.testing.assert_array_equal(moved["data"], near["data"])
        some = self._image(far, approx_freq=(25, 30))
        at = np.isin(
            near["coords"]["frequency"]["values"], some["coords"]["frequency"]["values"]
        )
        _same_image(some["data"], near["data"][:, at])

    @pytest.mark.parametrize("units", ["dimensionless", "m/m", "percent", "s"])
    def test_units_of_no_length(self, units):
        """Refused as dascore does; only distances of no unit are metres."""
        patch = NOISE.set_units(distance=units)
        rust, python = _both(_called("dispersion_phase_shift", self.SPEEDS), patch)
        _refused_alike(rust, python)
        assert isinstance(rust.error, UnitError)

    @pytest.mark.parametrize("place", [np.nan, np.inf, None])
    def test_missing_places(self, place):
        """A trace whose place is not known, or a line of no places."""
        if place is None:
            coords = {"time": NOISE.get_coord("time")}
            patch = type(NOISE)(data=NOISE.data, coords=coords, dims=NOISE.dims)
        else:
            patch = NOISE.update_coords(distance=[*np.arange(6.0), place])
        with pytest.raises(CoordError, match="every trace along distance"):
            self._image(patch)

    def test_refused_where_it_does_not_fit(self):
        """What it holds on the way is counted: it is refused or made, and
        the process goes on.
        """
        # one arena, as glibc may reserve 64 MiB for the pool's thread after
        # the script measured what it holds
        env = os.environ | {"DASRUST_NUM_THREADS": "1", "MALLOC_ARENA_MAX": "1"}
        script = [sys.executable, "-c", NO_ROOM_FOR_SPECTRA]
        ran = subprocess.run(script, env=env, capture_output=True, text=True)
        assert ran.returncode == 0, ran.stderr
        said = ran.stdout.split()
        assert said == sorted(said, reverse=True)
        assert set(said) == {"refused", "made"}

    @pytest.mark.parametrize("units", ["s", None])
    def test_lags_in_seconds(self, passing, units):
        """Numbers along lag_time are seconds, as other programs write lags."""
        lags = passing.rename_coords(time="lag_time")
        seconds = dasrust.get_coord(start=0.0, step=0.01, shape=400, units=units)
        got = self._image(lags.update_coords(lag_time=seconds))
        expected = self._image(passing)
        _same_image(got["data"], expected["data"])
        shown = [one["coords"]["frequency"]["values"] for one in (got, expected)]
        np.testing.assert_allclose(*shown, rtol=1e-12)

    @pytest.mark.parametrize("dim", ["lag_time", "time"])
    @pytest.mark.parametrize("units, size", [("ms", 1e3), ("s", 1), ("10 s", 0.1)])
    def test_numbers_with_units_of_time(self, dim, units, size):
        """Are read in them, as dascore reads them."""
        patch = NOISE.rename_coords(time=dim)
        call = _of_lines(_called("dispersion_phase_shift", self.SPEEDS))
        step, shape = 0.01 * size, patch.coord_shapes[dim]
        labels = dasrust.get_coord(start=0.0, step=step, shape=shape, units=units)
        rust, python = _both(call, patch.update_coords(**{dim: labels}))
        _assert_same(rust, python, _same_image)
        _same_image(rust.value["data"], self._image(NOISE)["data"])

    def test_text_for_times(self):
        """Refused as in dascore."""
        labels = [f"t{at:02}" for at in range(NOISE.coord_shapes["time"][0])]
        call = _called("dispersion_phase_shift", self.SPEEDS)
        rust, python = _both(call, NOISE.update_coords(time=labels))
        _refused_alike(rust, python)
        assert isinstance(rust.error, CoordError)

    @pytest.mark.parametrize("units", ["m", "dimensionless"])
    def test_numbers_that_are_no_times(self, passing, units):
        """Refused as in dascore."""
        labels = dasrust.get_coord(start=0.0, step=0.01, shape=400, units=units)
        call = _called("dispersion_phase_shift", self.SPEEDS)
        rust, python = _both(call, passing.update_coords(time=labels))
        _refused_alike(rust, python)
        assert isinstance(rust.error, UnitError)

    @pytest.mark.parametrize("normalize", ["phase", None])
    def test_coherence(self, normalize):
        """It says whether the values are how well the traces agree, which
        the units of strain, or of no unit, do not.
        """
        patch = NOISE.update_attrs(data_units="dimensionless", coherence="mine")
        attrs = self._image(patch, normalize=normalize)["attrs"]
        assert attrs["coherence"] is (normalize == "phase")

    def test_a_step_of_no_whole_nanosecond(self):
        """The frequencies are those of the step itself."""
        image = self._image(_labelled(time=_third(40)))
        got = image["coords"]["frequency"]["values"]
        np.testing.assert_allclose(got, np.arange(20) * 300 / 40, rtol=1e-15)

    @pytest.mark.parametrize(
        "patch, kwargs, kind, words",
        [
            ("uneven", {}, CoordError, "not evenly sampled"),
            ("gap", {}, CoordError, "it has no step"),
            ("(3, 1)", {}, ParameterError, "two or more samples along time"),
            ("attrs", {"approx_resolution": 1e9}, ParameterError, "No frequency lies"),
            ("attrs", {"approx_resolution": 1e-12}, MemoryError, "fit in memory"),
            ("attrs", {"approx_freq": (1 * HZ, 10)}, TypeError, "plain numbers"),
            ("attrs", {"distance_dim": "time"}, ParameterError, "one dimension"),
        ],
    )
    def test_refusals(self, patch, kwargs, kind, words):
        """A grid it cannot transform, and numbers it cannot read."""
        with pytest.raises(kind, match=words):
            self._image(PATCHES[patch], **kwargs)

    def test_taken_names(self):
        """A dimension of a name it makes."""
        patch = PATCHES["(3, 4, 18)"].rename_coords(shot="velocity")
        call = _called("dispersion_phase_shift", self.SPEEDS)
        rust, python = _both(call, patch)
        _refused_alike(rust, python)
        assert isinstance(rust.error, ParameterError)

    def test_what_rides_the_shots_stays(self):
        """Coordinates of the lines, and none of the traces or the times."""
        patch = PATCHES["(3, 4, 18)"].update_coords(
            source=("shot", np.arange(3) * 5.0),
            depth=("distance", np.arange(4.0)),
            size=(("shot", "distance"), np.ones((3, 4))),
        )
        call = _of_lines(_called("dispersion_phase_shift", self.SPEEDS))
        rust, python = _both(call, patch)
        _assert_same(rust, python, _same_image)
        assert set(rust.value["coords"]) == {"shot", "source", "velocity", "frequency"}


class TestAsDascore:
    """Every call gives on every patch what it gives in Python: its data,
    coordinates, attrs, history and ids, or its refusal, word for word or as
    `OWN_WORDS` has it.
    """

    @pytest.mark.parametrize(("call", "patch"), CASES)
    def test_alike(self, call, patch):
        """One call on one patch."""
        shown, name, (call, same) = call, call.split("(")[0], (CALLS | GIVEN)[call]
        rust, python = _both(call, PATCHES[patch])
        if (name, patch) == ("whiten", "falling") and "None" not in shown.split("=")[1]:
            # as along rising labels, where dascore fails (docs/deviations.md)
            python = run(call, None, PATCHES[patch].update_coords(time=_time(17)))
            _refused_alike(rust, python)
            if python.error is None:
                same(rust.value["data"], np.asarray(python.value.data))
            return
        for words, kind, calls, patches in LEAVES:
            if (
                shown.startswith(calls)
                and patch in patches
                and words in str(rust.error)
            ):
                assert type(rust.error) is kind
                return
        if name == "differentiate" and "out of bounds for axis" in str(python.error):
            # too few samples along uneven labels (docs/deviations.md)
            assert type(python.error) is IndexError
            assert type(rust.error) is ValueError
            assert "differentiate needs at least" in str(rust.error)
            return
        for calls, patches, words in GIVES:
            given = shown.startswith(calls) and patch in patches
            if given and words in str(python.error):
                assert rust.error is None
                if name == "detrend":
                    assert rust.value["data"].shape == PATCHES[patch].shape
                elif patch == "taken":
                    # the rider dascore has no place for is no sample
                    expected = np.asarray(run(call, None, NOISE).value.data)
                    same(rust.value["data"], expected)
                return
        apart = "time" not in shown and f"{name}(None" not in shown
        apart = apart and name not in ("correlate", "dispersion_phase_shift")
        if (name, patch) in CUT and not apart:
            if python.error is None:
                assert rust.error is None
                assert rust.value["dims"] == python.value.dims
                assert rust.value["attrs"]["history"] == python.value.attrs.history
                return
        if same is _fitted and python.error is None:
            same = same(PATCHES[patch], python.value)
        if name in TRANSFORMS and not python.error and not rust.error:
            before = PATCHES[patch].coords.coord_map if name == "whiten" else None
            _transform_met(rust.value["coords"], python.value.coords.coord_map, before)
        if (name, patch) == ("whiten", "amplitudes") and not python.error:
            # which are no spectrum to invert still (docs/deviations.md)
            for note in DFT_NOTES - {"_dft_real_after"}:
                assert note not in python.value.attrs.model_dump()
                rust.value["attrs"].pop(note, None)
        if (shown, patch) in BY_ONE:
            same = _where_both(same)
        _assert_same(rust, python, same)
        if (name, patch) not in REWORDED:
            _refused_alike(rust, python)

    @pytest.mark.parametrize(
        "name, args, kwargs",
        [
            *(("dft", ["time"], {}), ("stft", [], {"time": 0.1})),
            *(("hilbert", ["time"], {}), ("envelope", ["time"], {})),
            ("pass_filter", [], {"time": (1, 10)}),
            ("notch_filter", [], {"time": 10.0, "q": 2.0}),
            ("stalta", [], {"time": (0.05, 0.1)}),
            ("correlate", [], {"distance": 0, "samples": True}),
            *(("whiten", [], {"time": None}), ("resample", [], {"time": 0.02})),
        ],
    )
    def test_refusals_name_the_method(self, name, args, kwargs):
        """Of times with no step and in two segments: the method called, and
        what the Rust API has for them.
        """
        for patch, why in (
            (_uneven(_patch()), "no step. Put"),
            (_segments(_patch()), "2 segments. Select one of them, or put"),
        ):
            said = f"as required by {name}: it has {why} the samples on an even grid"
            with pytest.raises((CoordError, CoordDataError), match=re.escape(said)):
                getattr(RUST, name)(patch, *args, **kwargs)

    @pytest.mark.parametrize(
        "name, args, kwargs",
        [
            *((name, ["time"], {}) for name in ("integrate", "differentiate")),
            ("taper", [], {"time": 0.1}),
        ],
    )
    def test_a_gap_is_not_crossed(self, name, args, kwargs):
        """Uneven labels will do, and segments will not."""
        call = getattr(RUST, name)
        assert call(_uneven(_patch()), *args, **kwargs)["data"].shape == (3, 400)
        said = f"{name} does not cross from one of the 2 segments of time to the next. "
        with pytest.raises(CoordError, match=re.escape(said)):
            call(_segments(_patch()), *args, **kwargs)

    @pytest.mark.parametrize("n", [0, 1])
    def test_a_window_of_too_few_samples(self, n):
        """The samples it must hold, those there are, and those asked for."""
        said = f"time must hold 2 or more of its 400 samples, not {n}."
        for window in ({"time": n, "samples": True}, {"time": n / 100}):
            with pytest.raises(ParameterError, match=re.escape(said)):
                RUST.stft(_patch(), **window)

    @pytest.mark.parametrize(
        "name, kwargs, said",
        [
            ("pass_filter", {"time": (1, 50)}, "between 0 and 50.0, half the"),
            ("pass_filter", {"time": (1, 51)}, "between 0 and 50.0, half the"),
            ("pass_filter", {"time": (0, 5)}, "both left out; 0 does not."),
            ("notch_filter", {"time": 51, "q": 2.0}, "between 0, left out, and 50.0"),
            ("decimate", {"distance": 2}, "distance has 3 samples and the filter"),
        ],
    )
    def test_refusals_name_the_limits(self, name, kwargs, said):
        """Those of a frequency, and the dimension that is too short."""
        with pytest.raises(ValueError, match=re.escape(said)):
            getattr(RUST, name)(_patch(), **kwargs)

    @pytest.mark.parametrize("name", sorted(EVERY))
    def test_by_definition(self, name):
        """Each method once against the answer its definition gives."""
        call, patch, expected, part = ANSWERS[name]
        got = call(RUST, patch)["data"]
        assert got.shape == expected.shape
        bound = 1e-12 * np.abs(expected).max()
        close = np.testing.assert_allclose
        close(got[..., part], expected[..., part], rtol=0, atol=bound)

    @pytest.mark.parametrize("dtype", FLOATS)
    def test_ratios_of_signed_samples(self, dtype):
        """Within the means' bounds carried through the quotient, which are
        wide where a long mean is near zero (docs/deviations.md).
        """
        patch = _patch((3, 400), dtype)
        rust, python = _both(_called("stalta", time=(2, 11), samples=True), patch)
        got, expected = (
            rust.value["data"][:, 10:],
            np.asarray(python.value.data)[:, 10:],
        )
        data = np.asarray(patch.data, "float64")
        long = np.lib.stride_tricks.sliding_window_view(data, 11, axis=1).mean(axis=-1)
        bound = np.finfo(dtype).eps * (np.log2(11) + 3) * np.abs(data).max()
        assert (
            np.abs(got - expected) * np.abs(long) <= bound * (2 + np.abs(got))
        ).all()

    @staticmethod
    def _sampled(rate):
        """Samples at times a step of no whole nanosecond apart, and at the
        same times as numbers of seconds, of which dascore cuts nothing.
        """
        start, shape = np.datetime64("2023-01-01", "ns"), (4096,)
        times = dasrust.get_coord(start=start, step=(1, rate), shape=shape)
        numbers = dasrust.get_coord(start=0.0, step=1 / rate, shape=shape, units="s")
        patch = _labelled(time=times)
        return patch, patch.update_coords(time=numbers)

    @pytest.mark.parametrize("rate", [300, 1024, 204800])
    @pytest.mark.parametrize(
        "name, given",
        [
            ("pass_filter", lambda rate: {"time": (rate / 100, rate / 10)}),
            ("notch_filter", lambda rate: {"time": rate / 10, "q": 2.0}),
            ("differentiate", lambda rate: {"dim": "time"}),
            ("integrate", lambda rate: {"dim": "time"}),
        ],
    )
    def test_rates_of_no_whole_nanosecond(self, name, given, rate):
        """The corners, derivatives and integrals are those of the step
        itself (docs/deviations.md).
        """
        patch, numbers = self._sampled(rate)
        call = _called(name, **given(rate))
        _same_transform(call(RUST, patch)["data"], np.asarray(call(None, numbers).data))

    @pytest.mark.parametrize("rate", [300, 1024, 204800])
    def test_spectra_of_no_whole_nanosecond(self, rate):
        """The frequencies, the scale and the lags are those of the step itself."""
        patch, numbers = self._sampled(rate)
        for real in (True, None):
            got = RUST.dft(patch, "time", real=real)
            same = numbers.dft("time", real=real)
            _same_transform(got["data"], np.asarray(same.data))
            bins = np.arange(2049 if real else 4096) - (0 if real else 2048)
            held = got["coords"]["ft_time"]["values"]
            np.testing.assert_allclose(held, bins * (rate / 4096), rtol=1e-14)
        got = RUST.stft(patch, time=64, samples=True)
        same = numbers.stft(time=64, samples=True)
        _same_transform(got["data"], np.asarray(same.data))
        held = got["coords"]["ft_time"]["values"]
        np.testing.assert_allclose(held, np.arange(33) * (rate / 64), rtol=1e-14)
        starts, stops = (
            np.array(got["coords"][f"time_{end}"]["values"]).astype("int64")
            for end in ("start", "stop")
        )
        first = np.array(got["coords"]["_tile_index_time"]["values"])
        origin = patch.get_array("time").astype("int64")[0]
        for edge, at in ((starts, first), (stops, first + 64)):
            exact = [(2 * int(k) - 1) * 10**9 // (2 * rate) for k in at]
            np.testing.assert_array_equal(edge - origin, exact)
        got = RUST.correlate(patch, distance=1, samples=True)
        same = numbers.correlate(distance=1, samples=True)
        _same_transform(got["data"], np.asarray(same.data))
        held = got["coords"]["lag_time"]["values"].astype("int64")
        lags = range(-(held.size // 2), held.size - held.size // 2)
        np.testing.assert_array_equal(held, [lag * 10**9 // rate for lag in lags])

    @pytest.mark.parametrize("rate", [30, 1024, 204800, 3_000_000])
    def test_inverted_by_the_step_a_spectrum_tells(self, rate):
        """The exact one, or the one cut to whole nanoseconds that dascore took
        up to 1.0.0b1: each comes back, as from dascore.
        """
        patch, _ = self._sampled(rate)
        data, times = np.asarray(patch.data), patch.get_coord("time")
        whole = patch.update_coords(time=_time(times.size, round(10**9 / rate)))

        def saved(spectrum, name):
            """Of the whole step, beside the times themselves."""
            dims = spectrum.coords.dim_map[name]
            return spectrum.update_coords(**{name: (dims, times)})

        for real in (True, None):
            old = saved(whole.dft("time", real=real), "time")
            for held in (old, old.convert_units(ft_time="kHz")):
                for back in (RUST.idft(held)["data"], np.asarray(held.idft().data)):
                    _same_transform(back, data.astype(back.dtype))
        old = saved(whole.stft(time=64, samples=True), "_tile_source_time")
        for back in (RUST.istft(old)["data"], np.asarray(old.istft().data)):
            _same_transform(back, data)
        for real in (True, None):
            for made in (
                patch.dft("time", real=real),
                _taken_up(RUST.dft(patch, "time", real=real)),
            ):
                back = RUST.idft(made)["data"]
                _same_transform(back, data.astype(back.dtype))
        for size in (16, 64, 256):
            for made in (
                patch.stft(time=size, samples=True),
                _taken_up(RUST.stft(patch, time=size, samples=True)),
            ):
                _same_transform(RUST.istft(made)["data"], data)
                for left in (slice(1, None), slice(None, None, 2)):
                    bins = np.arange(size // 2 + 1)[left]
                    other = made.select(ft_time=bins, samples=True)
                    error = dasrust.exceptions.CoordDataError
                    with pytest.raises(error, match="other frequencies"):
                        RUST.istft(other)

    @pytest.mark.parametrize("real", [None, True])
    @pytest.mark.parametrize("step", [10_000_000, -10_000_000])
    def test_a_spectrum_is_the_sum(self, step, real):
        """Of the samples times the waves at their times, whichever way the
        labels run, and inverted to the samples.
        """
        patch = _labelled(time=_time(17, step))
        data, times = np.asarray(patch.data), np.arange(17) * (step / 1e9)
        got = RUST.dft(patch, "time", real=real)
        waves = np.outer(times, got["coords"]["ft_time"]["values"])
        _same_transform(got["data"], data @ np.exp(-2j * np.pi * waves) * 0.01)
        back = RUST.idft(_taken_up(got))["data"]
        assert back.dtype == ("float64" if real else "complex128")
        _same_transform(back, data.astype(back.dtype))

    def test_one_sided_spectra_are_inverted_last(self):
        """Or with the others: before them the samples are not real, and
        half of what they are is gone (docs/deviations.md).
        """
        patch = _patch((6, 40))
        data = np.asarray(patch.data)
        spectrum = _taken_up(RUST.dft(patch, None, real="time", pad=False))
        words = "Invert distance before it, or with it"
        with pytest.raises(dasrust.exceptions.ParameterError, match=words):
            RUST.idft(spectrum, "time")
        first = RUST.idft(spectrum, "distance")
        _same_transform(first["data"], np.fft.rfft(data) * 0.01)
        for back in (
            RUST.idft(_taken_up(first), "time"),
            RUST.idft(spectrum),
            RUST.idft(spectrum, ("time", "distance")),
        ):
            assert back["data"].dtype == "float64"
            _same_transform(back["data"], data)

    @pytest.mark.parametrize("last", BOTH)
    @pytest.mark.parametrize("at_once", [True, False])
    def test_the_data_type_comes_back(self, at_once, last):
        """With the last dimension inverted, however they were transformed: a
        patch with one yet transformed is a spectrum still (DASDAE/dasrust#49).
        """
        if at_once:
            spectrum = _taken_up(RUST.dft(NOISE, BOTH))
        else:
            spectrum = _taken_up(RUST.dft(NOISE, last))
            first = BOTH[last == "time"]
            spectrum = _taken_up(RUST.dft(spectrum, first))
        assert spectrum.attrs.data_type == "fourier_transform"
        half = RUST.idft(spectrum, BOTH[last == "time"])
        assert half["attrs"]["data_type"] == "fourier_transform"
        again = _taken_up(RUST.dft(_taken_up(half), BOTH[last == "time"]))
        for back in (RUST.idft(_taken_up(half)), RUST.idft(spectrum), RUST.idft(again)):
            assert back["dims"] == NOISE.dims
            assert back["attrs"]["data_type"] == "velocity"
            assert not DFT_NOTES & back["attrs"].keys()

    def test_the_data_type_of_windows_comes_back(self):
        """Where their spectra are transformed along the other dimension."""
        windows = NOISE.stft(time=16, samples=True)
        spectrum = _taken_up(RUST.dft(windows, "distance"))
        back = RUST.idft(spectrum, "distance")["attrs"]
        assert back["data_type"] == "fourier_transform"

    @pytest.mark.parametrize("step", [10_000_000, -10_000_000])
    def test_windows_are_sums(self, step):
        """Each spectrum that of its window's samples, tapered, about its
        middle, whichever way the labels run.
        """
        patch = _labelled(time=_time(17, step))
        got = RUST.stft(patch, time=6, samples=True)
        held = {name: coord["values"] for name, coord in got["coords"].items()}
        data = np.pad(np.asarray(patch.data), ((0, 0), (6, 6)))
        offsets = (np.arange(6) - 3) * (step / 1e9)
        waves = np.exp(-2j * np.pi * np.outer(held["ft_time"], offsets)) * 0.01
        starts = np.asarray(held["_tile_index_time"])
        cut = data[:, starts[:, None] + 6 + np.arange(6)] * held["_tile_analysis_time"]
        _same_transform(got["data"], np.einsum("dwn,fn->dfw", cut, waves))
        back = RUST.istft(_taken_up(got))["data"]
        _same_transform(back, np.asarray(patch.data))

    def test_one_sided_windows_are_inverted_last(self):
        """As one-sided spectra are (docs/deviations.md)."""
        windows = NOISE.stft(time=16, samples=True).dft("distance")
        words = "Invert distance before it"
        with pytest.raises(dasrust.exceptions.PatchError, match=words):
            RUST.istft(windows)
        back = RUST.istft(_taken_up(RUST.idft(windows, "distance")))["data"]
        _same_transform(back, np.asarray(NOISE.data))

    @pytest.mark.parametrize(
        "patch, dim",
        [
            (_patch((3, 2)).update_coords(time=_time(2, -10_000_000)), "time"),
            (PATCHES["complex"].select(distance=(0, 1), samples=True), "distance"),
        ],
        ids=["two falling labels", "one channel"],
    )
    def test_two_sided_from_zero(self, patch, dim):
        """Zero as the least frequency, or the only one, is no sign of a
        one-sided spectrum.
        """
        data = np.asarray(patch.data)
        back = RUST.idft(_taken_up(RUST.dft(patch, dim)), dim)["data"]
        assert back.dtype == "complex128"
        _same_transform(back, data.astype("complex128"))

    @pytest.mark.parametrize("n", [5, 75, 96])
    @pytest.mark.parametrize("dims", ["time", BOTH])
    def test_half_the_spectrum_of_complex_samples(self, dims, n):
        """Is none of real ones, though it has as many frequencies where their
        number was odd: it is refused, not taken for one (docs/deviations.md,
        DASDAE/dasrust#50).
        """
        patch = _patch((4, n)).hilbert("time")
        spectrum = _taken_up(RUST.dft(patch, dims, pad=False))
        half = spectrum.select(ft_time=(0, None))
        with pytest.raises(ParameterError, match="as dft gave it"):
            RUST.idft(half)
        whole = RUST.idft(spectrum)
        _same_transform(whole["data"], np.asarray(patch.data))
        assert not DFT_NOTES & whole["attrs"].keys()

    @pytest.mark.parametrize("complex_first", [True, False])
    @pytest.mark.parametrize("both", [True, False])
    def test_half_a_merged_spectrum(self, both, complex_first):
        """Is of complex samples where one member's is: a merge keeps the note
        that says so, though it is private.
        """
        patch = _patch((8, 75))
        analytic = patch.hilbert("time")
        other = analytic if both else patch.new(data=np.asarray(patch.data) + 0)
        members = []
        for k, of in enumerate(
            (analytic, other) if complex_first else (other, analytic)
        ):
            part = of.select(distance=(4 * k, 4 * k + 4), samples=True)
            members.append(_taken_up(RUST.dft(part, "time", pad=False)))
        merged = RUST.spool(members, [], after=[("merge", "distance")])[1]
        (merged,) = map(_taken_up, merged)
        assert merged.shape == (8, 75)
        with pytest.raises(ParameterError, match="as dft gave it"):
            RUST.idft(merged.select(ft_time=(0, None)))

    @pytest.mark.parametrize("join", ["merge", "concatenate"])
    def test_padded_spectra_joined(self, join):
        """The samples come back without their padding."""
        patch = _patch((6, 13))
        parts = [patch.select(distance=(k, k + 3), samples=True) for k in (0, 3)]
        spectra = [_taken_up(RUST.dft(part, "time", real=True)) for part in parts]
        (joined,) = RUST.spool(spectra, [], after=[(join, "distance")])[1]
        back = RUST.idft(_taken_up(joined))
        _same_transform(back["data"], np.asarray(patch.data))
        assert not any(name.startswith("_") for name in back["coords"])

    @pytest.mark.parametrize("join", ["merge", "concatenate"])
    @pytest.mark.parametrize("complex_samples", [False, True])
    def test_notes_of_joined_spectra(self, join, complex_samples):
        """Stay where all agree, as in dascore, and the data type comes back."""
        patch = _patch((6, 13))
        patch = patch.hilbert("time") if complex_samples else patch
        patch = patch.update_attrs(data_type="velocity")
        parts = [patch.select(distance=(k, k + 3), samples=True) for k in (0, 3)]
        spectra = [part.dft("time", pad=False) for part in parts]
        ((joined,), _) = RUST.spool(spectra, [], after=[(join, "distance")])[1:]
        spool = dasrust.spool(spectra)
        name = "chunk" if join == "merge" else join
        (expected,) = getattr(spool, name)(distance=None)
        held = expected.attrs.model_dump()
        noted = {name for name in held if name.startswith(("_dft_", "_pre_dft_"))}
        assert noted >= {"_dft_output", "_pre_dft_data_type"}
        got = {name: joined["attrs"][name] for name in DFT_NOTES & set(joined["attrs"])}
        assert got == {name: held[name] for name in noted}
        assert RUST.idft(_taken_up(joined))["attrs"]["data_type"] == "velocity"

    def test_spectra_of_other_padding_joined(self):
        """Each has 14 frequencies, of 13 samples and of 14: all 14 come back."""
        spectra = []
        for start, n in ((0, 13), (3, 14)):
            part = _patch((6, n)).select(distance=(start, start + 3), samples=True)
            spectra.append(_taken_up(RUST.dft(part, "time")))
        after = [("concatenate", "distance")]
        (joined,) = map(_taken_up, RUST.spool(spectra, [], after=after)[1])
        assert RUST.idft(joined)["data"].shape == (6, 14)

    @pytest.mark.parametrize("n", [7, 8])
    @pytest.mark.parametrize("falling", [False, True])
    def test_a_reversed_spectrum(self, n, falling):
        """Is refused, and gives the samples once it is reversed again: the
        whole one, and a one-sided one. So is the half below zero.
        """
        patch = _patch((3, n))
        patch = patch.flip("time") if falling else patch
        whole, half = (
            _taken_up(RUST.dft(patch, "time", real=real, pad=False))
            for real in (None, True)
        )
        for held in (whole, half, whole.select(ft_time=(None, 0))):
            with pytest.raises(CoordDataError, match="Reverse it before idft"):
                RUST.idft(held.flip("ft_time"))
        for held in (whole, half):
            back = RUST.idft(held.flip("ft_time").flip("ft_time"))["data"]
            _same_transform(back, np.asarray(patch.data).astype(back.dtype))

    @pytest.mark.parametrize("made_of", ["real", "complex", "both", "two calls"])
    def test_spectra_joined_end_to_end(self, made_of):
        """Whole, the samples come back; a half gives them, or is refused where
        a member's were complex, as in a merge.
        """
        patch = _patch((8, 7)).set_units("m/s")
        analytic, parts, members = patch.hilbert("time"), [], []
        for start in (0, 4):
            of = analytic if made_of == "complex" else patch
            if made_of == "both" and start:
                of = analytic
            part = of.select(distance=(start, start + 4), samples=True)
            parts.append(np.asarray(part.data).astype("complex128"))
            spectrum = _taken_up(RUST.dft(part, "time", pad=False))
            if made_of == "two calls":
                other = _taken_up(RUST.dft(spectrum, "distance", pad=False))
                spectrum = _taken_up(RUST.idft(other, "distance"))
            members.append(spectrum)
        after = [("concatenate", "distance")]
        (joined,) = map(_taken_up, RUST.spool(members, [], after=after)[1])
        assert joined.attrs.data_type == "fourier_transform"
        back = RUST.idft(joined)
        _same_transform(back["data"], np.concatenate(parts))
        assert q(back["attrs"]["data_units"]) == q("m/s")
        assert not DFT_NOTES & back["attrs"].keys()
        half = joined.select(ft_time=(0, None))
        if made_of in ("complex", "both"):
            with pytest.raises(ParameterError, match="as dft gave it"):
                RUST.idft(half)
        else:
            _same_transform(RUST.idft(half)["data"], np.concatenate(parts).real)

    def test_whitened_samples_transformed_and_back(self):
        """Whitening leaves no note, and takes no spectrum; whitened samples
        come back from their spectrum, as those before it do.
        """
        patch = _patch((4, 75)).set_units("m/s").update_attrs(data_type="velocity")
        with pytest.raises(ValueError, match="dascore"):
            RUST.whiten(patch.hilbert("time"), time=None)
        spectrum = _taken_up(RUST.dft(patch, "distance", pad=False))
        with pytest.raises(ValueError, match="dascore"):
            RUST.whiten(spectrum, time=None)
        for of in (patch, _taken_up(RUST.idft(spectrum)).real()):
            white = RUST.whiten(of, time=None)
            assert not DFT_NOTES & white["attrs"].keys()
            white = _taken_up(white)
            back = RUST.idft(_taken_up(RUST.dft(white, BOTH, real=True)))
            _same_transform(back["data"], np.asarray(white.data))
            assert back["attrs"]["data_type"] == "velocity"
            assert q(back["attrs"]["data_units"]) == white.attrs.data_units
            assert not DFT_NOTES & back["attrs"].keys()

    def test_the_image_of_samples_transformed_and_back(self):
        """Is that of the samples (`dispersion_phase_shift`), whose spectrum
        along the line has no places to image.
        """
        patch = _patch((24, 100))
        spectrum = _taken_up(RUST.dft(patch, "distance", real=True))
        velocities = np.array([100.0, 200.0, 400.0])
        with pytest.raises(PatchCoordinateError, match="distance"):
            RUST.dispersion_phase_shift(spectrum, velocities)
        back = _taken_up(RUST.idft(spectrum))
        got = RUST.dispersion_phase_shift(back, velocities)
        expected = RUST.dispersion_phase_shift(patch, velocities)
        np.testing.assert_allclose(got["data"], expected["data"], rtol=0, atol=1e-9)
        for key in ("data_type", "data_units"):
            assert got["attrs"][key] == expected["attrs"][key]
        assert not DFT_NOTES & got["attrs"].keys()

    def test_half_a_merged_spectrum_of_real_samples(self):
        """Is inverted as before the merge."""
        patch, members = _patch((8, 75)), []
        for start in (0, 4):
            part = patch.select(distance=(start, start + 4), samples=True)
            members.append(_taken_up(RUST.dft(part, "time", pad=False)))
        (merged,) = RUST.spool(members, [], after=[("merge", "distance")])[1]
        back = RUST.idft(_taken_up(merged).select(ft_time=(0, None)))
        _same_transform(back["data"], np.asarray(patch.data))
        assert not DFT_NOTES & back["attrs"].keys()

    @pytest.mark.parametrize("complex_samples", [False, True])
    @pytest.mark.parametrize("calls", [1, 2, 3])
    def test_no_inverse_is_wrong(self, calls, complex_samples):
        """Of three dimensions transformed in every order, in one call or more,
        and inverted in every order, of whole spectra and of the frequencies
        from zero up of one: each step gives the samples transformed along
        what is left, or refuses a half. A half that holds all there is of
        real samples is taken.
        """
        dims = ("distance", "time", "shot")
        patch = _patch((5, 7, 5), dims=dims).update_attrs(data_type="velocity")
        if complex_samples:
            patch = patch.new(data=patch.data + 1j * np.roll(patch.data, 1))

        def freed(left):
            kept = [dim for dim in dims if dim in left]
            return RUST.dft(patch, kept, pad=False)["data"] if kept else patch.data

        orders = list(itertools.permutations(dims))
        truth = {
            frozenset(left): np.asarray(freed(left))
            for n in range(4)
            for left in itertools.combinations(dims, n)
        }
        for order in orders:
            spectrum = patch
            for named in {1: [order], 2: [order[:1], order[1:]]}.get(
                calls, [[dim] for dim in order]
            ):
                spectrum = _taken_up(RUST.dft(spectrum, named, pad=False))
            _same_transform(np.asarray(spectrum.data), truth[frozenset(dims)])
            for back, half in itertools.product(orders, (None, *dims)):
                held, left = spectrum, set(dims)
                for dim in back:
                    if dim == half:
                        held = held.select(**{f"ft_{dim}": (0, None)})
                        if left != {dim} or complex_samples:
                            with pytest.raises((CoordDataError, ParameterError)):
                                RUST.idft(held, dim)
                            break
                    made = RUST.idft(held, dim)
                    left -= {dim}
                    _same_transform(made["data"], truth[frozenset(left)])
                    kind = "fourier_transform" if left else "velocity"
                    assert made["attrs"]["data_type"] == kind
                    held = _taken_up(made)
            for half in dims:
                held = spectrum.select(**{f"ft_{half}": (0, None)})
                if complex_samples:
                    with pytest.raises(ParameterError, match="as dft gave it"):
                        RUST.idft(held)
                else:
                    _same_transform(RUST.idft(held)["data"], np.asarray(patch.data))

    def test_half_a_spectrum_without_the_other_labels(self):
        """Is refused where the labels another dimension had are dropped: the
        samples along it are transformed still.
        """
        patch = _patch((5, 7))
        spectrum = _taken_up(RUST.dft(patch, BOTH, real="time", pad=False))
        with pytest.raises(ParameterError, match="half of what its samples have"):
            RUST.idft(spectrum.drop_coords("distance"), "time")

    @pytest.mark.parametrize("first", ["renamed", "dascore's inverse", "dascore's dft"])
    def test_a_note_refuses_no_real_samples(self, first):
        """Though one transform was renamed, or made or inverted by dascore."""
        patch = _patch((5, 7))
        if first == "dascore's dft":
            spectrum = patch.dft("time", real=True, pad=False)
            spectrum = _taken_up(RUST.dft(spectrum, "distance", pad=False))
            back = RUST.idft(spectrum)
        else:
            made = RUST.dft(patch, BOTH, real="time", pad=False)
            if first == "renamed":
                names = {"distance": "d", "ft_distance": "ft_d"}
                part = _taken_up(RUST.idft(_taken_up(made).rename_coords(**names), "d"))
            else:
                part = _taken_up(made).idft("distance")
            back = RUST.idft(part)
        _same_transform(back["data"], np.asarray(patch.data))

    @pytest.mark.parametrize("join", ["merge", "concatenate"])
    def test_joined_spectra_of_other_orders(self, join):
        """Transformed along the same dimensions in another order, or by
        dascore: real samples come back, and half of complex ones is refused.
        """
        dims = ("shot", "a", "b", "c")
        shape = (6, 5, 7, 5)
        data = np.random.default_rng(0).uniform(-1000, 1000, shape)
        coords = {dim: np.arange(n) * 1.0 for dim, n in zip(dims, shape, strict=True)}
        whole = dasrust.Patch(data=data, coords=coords, dims=dims)
        orders = (["a", "b", "c"], ["b", "a", "c"])

        def joined(make):
            parts = [
                make(whole.select(shot=(3 * k, 3 * k + 3), samples=True), k)
                for k in (0, 1)
            ]
            ((made,), _) = RUST.spool(parts, [], after=[(join, "shot")])[1:]
            return _taken_up(made)

        got = joined(
            lambda p, k: _taken_up(RUST.dft(p, orders[k], real=True, pad=False))
        )
        _same_transform(RUST.idft(got)["data"], np.asarray(whole.data))
        for noted in (0, 1):
            half = joined(
                lambda p, k, noted=noted: (
                    _taken_up(RUST.dft(p.hilbert("c"), "c", pad=False))
                    if k == noted
                    else p.dft("c", pad=False)
                )
            ).select(ft_c=(0, None))
            with pytest.raises(ParameterError, match="as dft gave it"):
                RUST.idft(half)

    def test_a_spectrum_transformed_again(self):
        """Along its frequencies, and back: it is the first spectrum still."""
        patch = _patch((4, 7)).hilbert("time").update_attrs(data_type="velocity")
        first = _taken_up(RUST.dft(patch, "time", pad=False))
        second = _taken_up(RUST.dft(first, "ft_time", pad=False))
        third = _taken_up(RUST.idft(second, "ft_ft_time"))
        _same_transform(np.asarray(third.data), np.asarray(first.data))
        assert third.attrs.data_type == "fourier_transform"
        with pytest.raises(ParameterError, match="as dft gave it"):
            RUST.idft(third.select(ft_time=(0, None)))
        back = RUST.idft(third)
        _same_transform(back["data"], np.asarray(patch.data))
        assert back["attrs"]["data_type"] == "velocity"

    def test_notes_are_of_the_samples_transformed(self):
        """Not of an earlier spectrum, of which nothing is transformed yet:
        neither that the samples were complex nor their data type.
        """
        patch = _patch((8, 16)).update_attrs(data_type="velocity").hilbert("time")
        spectrum = _taken_up(RUST.dft(patch, "time"))
        left = spectrum.abs().select(ft_time=(0, 0)).squeeze("ft_time")
        left = left.update_attrs(data_type="strain")
        assert left.attrs.model_dump()["_dft_real_after"] is None
        back = RUST.idft(_taken_up(RUST.dft(left, "distance", real=True)))
        _same_transform(back["data"], np.asarray(left.data))
        assert back["attrs"]["data_type"] == "strain"
        assert not DFT_NOTES & back["attrs"].keys()

    @pytest.mark.parametrize("whitened", [False, True])
    def test_real_samples_of_a_spectrum(self, whitened):
        """Its magnitudes, whitened or not, transformed one-sided along the
        other dimension come back before the first is inverted, and by
        themselves; what is transformed after them is inverted before.
        """
        patch = _patch((9, 16)).update_attrs(data_type="velocity")
        real = _taken_up(RUST.dft(patch, "time", pad=False)).abs()
        if whitened:
            real = _taken_up(RUST.whiten(real, distance=None))
        half = _taken_up(RUST.dft(real, "distance", real=True, pad=False))
        back = RUST.idft(half, "distance")
        assert back["data"].dtype == "float64"
        _same_transform(back["data"], np.asarray(real.data))
        assert back["attrs"]["data_type"] == "fourier_transform"
        both = _taken_up(RUST.dft(patch, "distance", real=True, pad=False))
        both = _taken_up(RUST.dft(both, "time", pad=False))
        with pytest.raises(ParameterError, match="Invert time before it"):
            RUST.idft(both, "distance")

    def test_a_data_type_set_since(self):
        """Stays with the inverse, as in dascore."""
        spectrum = _taken_up(RUST.dft(NOISE, "time")).update_attrs(data_type="own")
        assert RUST.idft(spectrum)["attrs"]["data_type"] == "own"

    @pytest.mark.parametrize("along", BOTH)
    def test_a_name_that_is_taken(self, along):
        """No coordinate is lost to a dimension that would have its name."""
        labels = np.arange(NOISE.shape[NOISE.dims.index(along)])
        patch = NOISE.update_coords(ft_time=(along, labels))
        spectrum = _taken_up(RUST.dft(NOISE, "time"))
        places = np.arange(NOISE.shape[NOISE.dims.index("distance")])
        for call, held in (
            (_called("dft", "time"), patch),
            (_called("whiten", time=None), patch),
            (_called("idft"), spectrum.update_coords(time=("distance", places))),
        ):
            rust, python = _both(call, held)
            assert type(rust.error) is type(python.error) is ParameterError
            assert "Rename that" in str(rust.error)
        free = NOISE.update_coords(ft_time=(None, np.arange(4)))
        assert RUST.dft(free, "time")["dims"] == ("distance", "ft_time")

    def test_half_the_spectrum_of_real_samples(self):
        """Holds them all, whether `dft` or a selection left the rest out."""
        patch = _patch((4, 75))
        for dims in ("time", BOTH):
            spectrum = _taken_up(RUST.dft(patch, dims, pad=False))
            back = RUST.idft(spectrum.select(ft_time=(0, None)))["data"]
            assert back.dtype == "float64"
            _same_transform(back, np.asarray(patch.data))

    @pytest.mark.parametrize("rate", [300, 1024, 99.98])
    @pytest.mark.parametrize("n", [2, 97, 999, 3000])
    def test_zero_frequency(self, n, rate):
        """Labelled zero, each other a whole number of spacings from it."""
        times = dasrust.get_coord(start=0.0, step=1 / rate, shape=(n,), units="s")
        patch = _patch((1, n), dims=("distance", "time")).update_coords(time=times)
        held = RUST.dft(patch, "time", pad=False)["coords"]["ft_time"]
        assert held["values"][n // 2] == 0
        bins = np.arange(n) - n // 2
        np.testing.assert_allclose(held["values"], bins * held["step"], rtol=1e-15)
        held = RUST.correlate(patch, distance=0, samples=True)["coords"]["lag_time"]
        assert (held["values"] == 0).sum() == 1

    @pytest.mark.parametrize("real", [None, True])
    def test_riders_keep_their_types(self, real):
        """Whole numbers past 2**53 and durations too, where the dimension
        is padded (docs/deviations.md).
        """
        riders = {
            "id": 2**60 + np.arange(97),
            "delay": np.arange(97).astype("timedelta64[ms]"),
            "good": np.arange(97) % 3 == 0,
            "name": np.array([f"s{i}" for i in range(97)]),
        }
        patch = NOISE.update_coords(**{k: ("time", v) for k, v in riders.items()})
        edges = {"time_start": patch.get_array("time"), "time_stop": _time(98)[1:]}
        patch = patch.update_coords(**{k: ("time", v) for k, v in edges.items()})
        spectrum = RUST.dft(patch, "time", real=real)
        assert spectrum["coords"]["time"]["values"].shape == (98,)
        back = RUST.idft(_taken_up(spectrum))["coords"]
        for name in (*riders, *edges):
            expected = patch.get_array(name)
            for got in (spectrum["coords"][f"_time_associated_{name}"], back[name]):
                assert got["values"].dtype == expected.dtype
                np.testing.assert_array_equal(got["values"], expected)

    @pytest.mark.skipif(sys.platform != "linux", reason="limits a process's memory")
    def test_more_than_fits(self):
        """Refused before any of it is made."""
        done = subprocess.run(
            [sys.executable, "-c", NO_ROOM_FOR_TWO], capture_output=True, text=True
        )
        assert done.returncode == 0, done.stderr
        assert done.stdout.count("do not fit in memory") == 4

    def test_a_dimension_named_twice(self):
        """Refused before its samples are transformed twice."""
        for name, patch in (("dft", NOISE), ("idft", NOISE.dft("time"))):
            with pytest.raises(dasrust.exceptions.ParameterError, match="named twice"):
                getattr(RUST, name)(patch, ("time", "time"))

    @pytest.mark.parametrize("units", ["m", "ft", "1/m", "s", "ms", "10 m", None])
    def test_units_of_spectra(self, units):
        """One over the dimension's along the frequencies, and back."""
        patch = NOISE.set_units(distance=units)
        for held in (_called("dft", "distance"), _called("dft", None)):
            rust, python = _both(held, patch)
            _transform_met(rust.value["coords"], python.value.coords.coord_map)
            _assert_same(rust, python, _same_transform)
            rust, python = _both(_called("idft"), python.value)
            _assert_same(rust, python, _same_transform)

    @pytest.mark.parametrize("name", ["whiten", "correlate"])
    def test_notes_of_another_data_type(self, name):
        """What dft noted goes with the data type it gave."""
        magnitudes = NOISE.dft("distance", real="distance").real()
        given = {
            "whiten": {"time": None},
            "correlate": {"ft_distance": 1, "samples": True},
        }
        for patch in (magnitudes, magnitudes.differentiate("ft_distance")):
            rust, python = _both(_called(name, **given[name]), patch)
            theirs = python.value.attrs.model_dump().keys()
            assert DFT_NOTES & rust.value["attrs"].keys() == DFT_NOTES & theirs

    def test_the_slope_of_one_sample(self):
        """Is refused in words, where dascore passes on NumPy's IndexError
        (docs/deviations.md).
        """
        patch = _patch((3, 1)).update_coords(time=np.array([5.0]))
        with pytest.raises(ValueError, match="time has 1 samples"):
            RUST.differentiate(patch, "time")
        with pytest.raises(IndexError):
            patch.differentiate("time")

    def test_lags_along_falling_times(self):
        """Are those along rising ones."""
        falling = PATCHES["falling"]
        call = _called("correlate", distance=1, samples=True)
        rust, _ = _both(call, falling)
        lags = falling.sort_coords("time").correlate(distance=1, samples=True)
        _same_transform(rust.value["data"][:, ::-1], lags.data)
        times = rust.value["coords"]["lag_time"]["values"]
        np.testing.assert_array_equal(times[::-1], lags.get_array("lag_time"))

    @pytest.mark.parametrize(
        "source", [4.0, 2.5, np.array([6.0, 2.0]), q("50 percent")]
    )
    def test_sources_along_falling_labels(self, source):
        """A label is the same trace whichever way the labels run."""
        rising = _patch((4, 40)).update_coords(distance=np.arange(4) * 2.0)
        falling = rising.sort_coords("distance", reverse=True)
        got, expected = (RUST.correlate(p, distance=source) for p in (falling, rising))
        np.testing.assert_array_equal(got["data"][::-1], expected["data"])
        sources = [x["coords"]["source_distance"]["values"] for x in (got, expected)]
        np.testing.assert_array_equal(*sources)
        # a position counts from the first trace
        first = RUST.correlate(falling, distance=np.array([0, -1]), samples=True)
        ends = RUST.correlate(falling, distance=np.array([6.0, 0.0]))
        np.testing.assert_array_equal(first["data"], ends["data"])

    @pytest.mark.parametrize("samples", [False, True])
    @pytest.mark.parametrize(
        "labels",
        [
            *([5, 3, 2], [2.0, 9.0, 4.0], ["a", "b", "c"], ["b", "a", "c"]),
            *(np.array([1, 2, 5], f"m8[{unit}]") for unit in ("ns", "ms", "D")),
            np.array([5, 1, 2], "M8[s]"),
        ],
    )
    def test_every_source(self, labels, samples):
        """Every trace is one, in whatever order the labels are."""
        patch = _patch((3, 40)).update_coords(distance=np.array(labels))
        call = _called("correlate", distance=None, samples=samples)
        rust, python = _both(call, patch)
        _assert_same(rust, python, _same_transform)
        assert rust.error is None

    @pytest.mark.parametrize("name", ["pass_filter", "resample"])
    def test_a_dimension_in_tens_of_metres(self, name):
        """Reads no amount with units."""
        given = {"pass_filter": (20 * M, None), "resample": 5 * M}[name]
        patch = _patch((60, 40)).set_units(distance="10 m")
        rust, python = _both(_called(name, distance=given), patch)
        _refused_alike(rust, python)
        assert isinstance(rust.error, UnitError)

    def test_a_band_that_ends_on_the_grid(self):
        """Is whitened where rounding puts it past the last frequency."""
        past = RUST.whiten(_patch(), time=(5.0, 50.00000001))["data"]
        np.testing.assert_array_equal(past, RUST.whiten(_patch(), time=(5, 50))["data"])

    def test_sources_along_text(self):
        """Are positions, and the refusal of others says so."""
        patch = _patch((3, 40)).update_coords(distance=["a", "b", "c"])
        with pytest.raises(TypeError, match="distance are text, along which"):
            RUST.correlate(patch, distance=0)
        lags = RUST.correlate(patch, distance=1, samples=True)["data"]
        # what dascore refuses first is refused so here too
        unsorted = _patch((3, 40)).update_coords(distance=["b", "a", "c"])
        with pytest.raises(CoordError, match="sorted labels"):
            RUST.correlate(unsorted, distance=0)
        numbered = RUST.correlate(_patch((3, 40)), distance=1, samples=True)["data"]
        np.testing.assert_array_equal(lags, numbered)

    def test_a_source_past_an_index(self):
        """Refused as numpy's cast of it to an index is, whatever that
        gives.
        """
        rust, python = _both(_called("correlate", distance=1e300, samples=True), NOISE)
        assert type(rust.error) is type(python.error)
        assert "no source at 1e+300: distance has" in str(rust.error)

    def test_windows_not_as_cut(self):
        """A window held twice and frequencies without the first are refused."""
        windows = NOISE.stft(time=8, samples=True)
        starts = np.array(windows.get_array("_tile_index_time"))
        starts[1] = starts[0]
        twice = windows.update_coords(_tile_index_time=("time", starts))
        high = windows.select(ft_time=(1, None), samples=True)
        for patch, why in ((twice, "twice"), (high, "other frequencies")):
            with pytest.raises(dasrust.exceptions.CoordDataError, match=why):
                RUST.istft(patch)

    @pytest.mark.parametrize("sources", [0, -1, [2, 0], 3])
    def test_text_labels(self, sources):
        """Traces of text labels are sources by their positions."""
        labels = np.array(["ST1", "ST2", "ST3"])
        patch = _patch((3, 40)).update_coords(distance=labels)
        given = sources if np.ndim(sources) == 0 else np.array(sources)
        call = _called("correlate", distance=given, samples=True)
        rust, python = _both(call, patch)
        _assert_same(rust, python, _same_transform)
        assert (sources == 3) == (python.error is not None)

    def test_correlated_twice(self):
        """Two dimensions of sources of one name are refused."""
        once = NOISE.correlate(distance=0, samples=True)
        call = _called("correlate", distance=1, samples=True, lag_dim="lag_time")
        rust, python = _both(call, once)
        assert type(rust.error) is type(python.error)
        assert "already has a dimension source_distance" in str(rust.error)

    @pytest.mark.parametrize("kind", ["datetime64[ns]", "timedelta64[ns]"])
    @pytest.mark.parametrize("given", ["datetime64[ns]", "timedelta64[ns]"])
    def test_sources_of_the_other_kind_of_time(self, kind, given):
        """A duration is an instant since 1970, and the other way round."""
        patch = _patch((3, 40)).update_coords(distance=np.arange(3).astype(kind))
        call = _called("correlate", distance=np.array([1], given))
        rust, python = _both(call, patch)
        assert python.error is None
        _assert_same(rust, python, _same_transform)

    @pytest.mark.parametrize("kind", ["datetime64[ns]", "timedelta64[ns]"])
    @pytest.mark.parametrize("given, error", [("NaT", ValueError), (1, TypeError)])
    def test_times_among_numbers(self, kind, given, error):
        """A missing one is refused as a missing number is."""
        call = _called("correlate", distance=np.array([given], kind))
        rust, python = _both(call, NOISE)
        _refused_alike(rust, python)
        assert isinstance(rust.error, error)

    def test_infinite_sources(self):
        """No lag of a trace with a source that is not finite is."""
        patch = _patch((2, 2)).new(data=np.array([[np.inf, 0.0], [1.0, 1.0]]))
        rust, python = _both(_called("correlate", distance=0.0), patch)
        assert np.isnan(python.value.data).all()
        _assert_same(rust, python)

    def test_magnitudes_of_odd_windows(self):
        """Real spectra are inverted as complex ones."""
        magnitudes = NOISE.stft(time=5, samples=True, nfft=9).abs()
        got = RUST.istft(magnitudes)["data"]
        held = magnitudes.new(data=magnitudes.data.astype("complex128"))
        _same_transform(got, held.istft().data)

    @pytest.mark.parametrize("rate", [100, 1024, 48_000])
    @pytest.mark.parametrize("unit", ["kHz", "1/minute", None])
    @pytest.mark.parametrize("single", [False, True])
    def test_windows_in_other_units(self, rate, unit, single):
        """Frequencies converted, without a unit, or rounded to single
        precision are inverted as they were.
        """
        patch, _ = self._sampled(rate)
        windows = patch.stft(time=3000, samples=True)
        change = windows.convert_units if unit else windows.set_units
        windows = change(ft_time=unit)
        if single:
            labels = windows.get_array("ft_time").astype("float32")
            windows = windows.update_coords(ft_time=labels).set_units(ft_time=unit)
        for back in (RUST.istft(windows)["data"], np.asarray(windows.istft().data)):
            _same_transform(back, np.asarray(patch.data))

    @pytest.mark.parametrize("why", ["shifted", "uneven", "a label", "one", "unit"])
    def test_windows_of_other_frequencies(self, why):
        """Are refused, as by dascore, however near the labels are."""
        n = 2**18 if why == "one" else 8
        patch = dasrust.Patch(np.ones(n), {"t": np.arange(n)}, ("t",)).set_units(t="s")
        windows = patch.stft(t=n, samples=True)
        freqs = np.array(windows.get_array("ft_t"))
        if why == "unit":
            windows = windows.set_units(ft_t="kHz")
        elif why == "one":
            left = np.delete(np.arange(n // 2 + 1), -2)
            windows = windows.select(ft_t=left, samples=True)
        else:
            freqs += 0.05 if why == "shifted" else 0
            freqs[2] = {"uneven": 0.265, "a label": np.nan}.get(why, freqs[2])
            windows = windows.update_coords(ft_t=freqs).set_units(ft_t="Hz")
        rust, python = _both(_called("istft"), windows)
        assert isinstance(python.error, CoordError)
        assert isinstance(rust.error, CoordError)
        assert "other frequencies" in str(rust.error)

    def test_windows_of_no_frequency(self):
        """Are refused, as by dascore."""
        none = NOISE.stft(time=8, samples=True).select(ft_time=(0, 0), samples=True)
        rust, python = _both(_called("istft"), none)
        assert isinstance(python.error, CoordError)
        assert isinstance(rust.error, CoordError)

    def test_windows_of_no_weight(self):
        """The two samples of a Hann window are zeros, which dascore divides
        by (docs/deviations.md).
        """
        windows = NOISE.stft(time=2, samples=True)
        assert np.isnan(windows.istft().data).all()
        with pytest.raises(dasrust.exceptions.ParameterError, match="no tile weights"):
            RUST.istft(windows)

    @pytest.mark.parametrize("dim", ["time", "distance"])
    def test_nothing_to_invert(self, dim):
        """Spectra of no windows, or of no traces."""
        none = NOISE.stft(time=8, samples=True).select(**{dim: (0, 0)}, samples=True)
        rust, python = _both(_called("istft"), none)
        assert type(rust.error) is type(python.error) is ValueError

    def test_transforms_shorter_than_windows(self):
        """Attrs no `stft` gives are refused."""
        windows = NOISE.stft(time=8, samples=True, overlap=None)
        low = windows.select(ft_time=(0, 1), samples=True)
        with pytest.raises(dasrust.exceptions.CoordDataError, match="shorter"):
            RUST.istft(low.update_attrs(_stft_mfft_time=7))

    def test_names_of_the_stack(self):
        """Names dascore takes on the way to the spectra are refused."""
        riding = np.arange(NOISE.shape[NOISE.dims.index("time")])
        for name in ("time_offset", "time_stop", "_tile_index_time"):
            patch = NOISE.update_coords(**{name: ("time", riding)})
            rust, python = _both(_called("stft", time=8, samples=True), patch)
            _refused_alike(rust, python)
            assert name in str(rust.error)

    @pytest.mark.skipif(
        sys.platform != "linux", reason="other systems promise memory they lack"
    )
    def test_more_than_fits_in_memory(self):
        """Refused before any of it is made."""
        long, many = _patch((1, 1_000_000)), _patch((200_000, 2))
        with pytest.raises(MemoryError, match="do not fit"):
            RUST.stft(long, time=100_000, overlap=99_999, samples=True)
        with pytest.raises(MemoryError, match="do not fit"):
            RUST.correlate(many, distance=None)


class TestLargestLag:
    """`correlate` of the lags to a largest one, which dascore has not:
    dascore's lags cut to them.
    """

    @pytest.mark.parametrize(
        "patch",
        (
            *("attrs", "float32", "int16", "transposed", "missing", "flat", "riders"),
            *("(3, 1)", "(3, 2)", "(3, 4, 18)", "middle", "feet"),
        ),
    )
    @pytest.mark.parametrize("steps", [0, 1, 7, 40, 96, 150, 10_000])
    @pytest.mark.parametrize("normalize", [False, True])
    def test_dascores_cut(self, patch, steps, normalize):
        """Of any length to past the record, whose lags are then all."""
        patch = PATCHES[patch]
        given = {"distance": 1, "samples": True, "normalize": normalize}
        given["lag_dim"] = "time"
        got = RUST.correlate(patch, max_lag=steps / 100, **given)
        whole = patch.correlate(**given)
        lags = whole.get_coord("lag_time")
        lags = np.round(lags.values / np.timedelta64(10, "ms")).astype(int)
        cut = whole.select(lag_time=np.abs(lags) <= steps)
        held = got["coords"]["lag_time"]
        labels = held["values"] / np.timedelta64(10, "ms")
        np.testing.assert_array_equal(np.round(labels), lags[np.abs(lags) <= steps])
        assert (labels == 0).sum() == 1
        assert got["dims"] == cut.dims
        _same_transform(got["data"], np.asarray(cut.data))

    def test_the_sums(self):
        """Within rounding of the products summed, on each side of zero."""
        _, patch, expected, _ = ANSWERS["correlate"]
        got = RUST.correlate(patch, distance=0, samples=True, max_lag=0.3)
        at = expected.shape[1] // 2
        expected = expected[:, at - 30 : at + 31]
        bound = 1e-12 * np.abs(expected).max()
        np.testing.assert_allclose(got["data"], expected, rtol=0, atol=bound)

    @pytest.mark.parametrize("most", [0.05, 50 * MS, 0.0549, 0.05 * (1 - 1e-12)])
    def test_lengths(self, most):
        """In seconds or as a length of time, to the whole step within it."""
        got = RUST.correlate(NOISE, distance=0, samples=True, max_lag=most)
        assert got["data"].shape == (7, 11, 1)
        # the attrs tell it apart from the correlation of every lag
        whole = RUST.correlate(NOISE, distance=0, samples=True)
        assert "max_lag=" in got["attrs"]["history"][-1]
        assert "max_lag" not in whole["attrs"]["history"][-1]
        assert got["attrs"]["data_id"] != whole["attrs"]["data_id"]

    def test_along_distance(self):
        """In the units of the dimension: 2 m apart."""
        given = {"time": 3, "samples": True}
        got = RUST.correlate(NOISE, max_lag=5.0, **given)
        labels = got["coords"]["lag_distance"]["values"]
        np.testing.assert_allclose(labels, [-4, -2, 0, 2, 4], rtol=0, atol=1e-12)
        feet = RUST.correlate(NOISE, max_lag=5 * M, **given)
        np.testing.assert_array_equal(feet["data"], got["data"])

    @pytest.mark.parametrize("most", [-0.01, float("nan"), -5 * MS])
    def test_refusals(self, most):
        """No length."""
        with pytest.raises(ParameterError, match="max_lag must be zero or more"):
            RUST.correlate(NOISE, distance=0, samples=True, max_lag=most)


class TestWhiten:
    """What differs from dascore's whitening on purpose."""

    @pytest.mark.parametrize("dtype", FLOATS)
    @pytest.mark.parametrize("smooth", [None, 4.0])
    @pytest.mark.parametrize("water", [None, 0.05])
    def test_a_trace_that_cannot_be_whitened(self, dtype, smooth, water):
        """Is NaN, and changes no other; dascore makes a dead trace without
        smoothing a spike.
        """
        whole = _patch((5, 400), dtype)
        patch = _with(whole, (1, 0), ((3, 50), np.nan), ((4, 7), np.inf))
        given = {"time": (5, 10, 30, 40), "smooth_size": smooth, "water_level": water}
        got = RUST.whiten(patch, **given)["data"]
        live = patch.select(distance=np.array([0, 2]), samples=True)
        expected = np.asarray(live.whiten(**given).data)
        assert np.isfinite(expected).all()
        _same_whitened(got[[0, 2]], expected)
        assert np.isfinite(got[[0, 2]]).all() and np.isnan(got[3:]).all()
        # which a water level leaves zero, as dascore's
        lifted = smooth is not None and water is not None
        assert (got[1] == 0).all() if lifted else np.isnan(got[1]).all()

    def test_a_frequency_the_trace_has_nothing_at(self):
        """Stays without any where the amplitudes about it are zero too, and
        the trace is whitened at the others: dascore's fast transform leaves a
        rounding there, which it raises to one.
        """
        data = np.array([[2, 2, 1, 1, -1, 0, -2, -1, 2, 0]], "int16")
        got = RUST.whiten(_like(data), time=None, smooth_size=5.0)["data"]
        spectrum, made = np.fft.rfft(data), np.fft.rfft(got * 0.01)
        np.testing.assert_allclose(made[:, -1], 0, atol=1e-12)
        phases = spectrum[:, :-1] / np.abs(spectrum[:, :-1])
        np.testing.assert_allclose(made[:, :-1], phases, atol=1e-12)

    @pytest.mark.parametrize("water", [None, 0.05])
    def test_a_transform_that_overflows(self, water):
        """Makes its trace NaN, and no other."""
        data = np.random.default_rng(42).normal(size=(2, 10_000)).astype("f4")
        data[0] *= 1e36
        given = {"time": None, "smooth_size": 5.0, "water_level": water}
        got = RUST.whiten(_like(data), **given)["data"]
        assert np.isnan(got[0]).all()
        alone = RUST.whiten(_like(data[1:]), **given)["data"]
        assert np.isfinite(alone).all()
        np.testing.assert_array_equal(got[1:], alone)

    def test_falling_labels(self):
        """Stay, and the samples are whitened as along rising ones."""
        falling = PATCHES["falling"]
        rising = falling.update_coords(time=_time(17))
        given = {"time": (2.0, 14.0, 30.0, 45.0), "smooth_size": 5.0}
        got, expected = (RUST.whiten(p, **given) for p in (falling, rising))
        np.testing.assert_array_equal(got["data"], expected["data"])
        times = got["coords"]["time"]["values"]
        np.testing.assert_array_equal(times, falling.get_array("time"))

    @pytest.mark.parametrize("rate", [100, 1024, 44_100, 48_000])
    def test_a_band_of_two_frequency_steps(self, rate):
        """Is taken wherever it lies, and a narrower one refused."""
        start = np.datetime64("2023-01-01", "ns")
        time = dasrust.get_coord(start=start, step=(1, rate), shape=(100,))
        patch = _patch((2, 100)).update_coords(time=time)
        hertz = patch.dft("time", real=True).get_array("ft_time")
        for low, high in zip(hertz[:-2], hertz[2:], strict=True):
            _check(_called("whiten", time=(low, high)), patch, 1e-9)
        narrow = _called("whiten", time=(hertz[3], hertz[5] - 1e-3 * hertz[1]))
        rust, python = _both(narrow, patch)
        assert type(rust.error) is type(python.error) is ParameterError

    def test_a_smoothing_of_no_frequency(self):
        """Is refused; dascore's filter fails on it."""
        patch = _like(np.array([[0.0, 1.0]]))
        with pytest.raises(ParameterError, match="spans no frequency"):
            RUST.whiten(patch, time=None, smooth_size=1e-322)

    @pytest.mark.parametrize("water", [None, 0.05])
    def test_traces_apart(self, water):
        """Each trace is whitened alike alone and beside others."""
        patch = _with(_patch((4, 400)), (2, 1e-3))
        given = {"time": (5, 10, 30, 40), "smooth_size": 2.0, "water_level": water}
        whole = RUST.whiten(patch, **given)["data"]
        for k in range(4):
            alone = patch.select(distance=np.array([k]), samples=True)
            np.testing.assert_array_equal(
                RUST.whiten(alone, **given)["data"][0], whole[k]
            )
