"""
The Rust API's processing methods against dasrust's Python patch, which the
boundary suite keeps equal to dascore's, through `_engine._rust_api`: the
data, the coordinates, the history and ids, and what each refuses.

Kernels both run are compared exactly. The Rust API designs its filters
itself, in its own order of operations, so its sections differ from scipy's
in the last bits, and a filtered sample by `_close`'s bounds.
"""

import itertools
import re
import subprocess
import sys
from fractions import Fraction

import numpy as np
import pytest
from dascore.exceptions import CoordDataError, CoordError
from dascore.units import get_quantity as q
from scipy.interpolate import interp1d
from scipy.signal import (
    cheby1,
    firwin,
    get_window,
    iirfilter,
    iirnotch,
    resample,
    sos2tf,
    sosfilt_zi,
)

import dasrust
from dasrust import _engine
from rust_api.test_patch import _assert_same, _both, run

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
        if rust is None:
            return getattr(patch, name)(*args, **kwargs)
        return getattr(rust, name)(patch, *args, **kwargs)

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
    """A refusal has dascore's class and message, but for the names of its
    own functions and how it shows coordinates and arrays.
    """
    if python.error is not None:
        assert type(rust.error) is type(python.error)
        said = str(python.error).replace("_get_idft_dims_steps_axis", "idft")
        if "missing required coordinates" in said:
            # in a set's order
            assert sorted(str(rust.error)) == sorted(said)
            return
        said = re.sub(r"NumericCoord\(.* \)", "<coordinate>", said)
        said = re.sub(
            r"array\((\[.*?\])(,\s+dtype=\S+)?\)",
            lambda held: f"array({held[1].replace(',', '')})",
            said,
        )
        assert str(rust.error).split() == said.split()


def _check(call, patch, bound=1e-12, single=2e-7):
    """The Rust API gives what the Python patch gives, refusals by their
    class and message.
    """
    rust, python = _both(call, patch)
    _assert_same(rust, python, _close(bound, single))
    _refused_alike(rust, python)


def _check_with(expected, call, patch, bound=0, single=0):
    """As `_check`, the samples compared with those expected instead."""
    rust, python = _both(call, patch)
    close = _close(bound, single)
    _assert_same(
        rust, python, lambda got, held: close(got, expected.astype(held.dtype))
    )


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

    BANDS = ((None, 5), (2.5, None), (1, 10), (0.5, 45.0), (12.5, 37.5))

    @pytest.mark.parametrize("dtype", (*FLOATS, "int32", "int64"))
    @pytest.mark.parametrize("band", BANDS)
    def test_dtypes(self, dtype, band):
        """float32 stays float32 and integers become float64."""
        _check(_called("pass_filter", time=band), _patch(dtype=dtype))

    @pytest.mark.parametrize("dtype", INTS)
    def test_integers_are_filtered_as_float64(self, dtype):
        """Where scipy extends each lane in the integers' own dtype, which
        wraps (docs/deviations.md, DASDAE/dasrust#24).
        """
        info = np.iinfo(dtype)
        steps = np.random.default_rng(3).integers(0, 5, (3, 400))
        data = np.array([info.min, info.max // 2, info.max], dtype)[steps % 3]
        patch = _patch().new(data=data)
        floats = patch.new(data=data.astype("float64"))
        got = RUST.pass_filter(patch, time=(2, 20))["data"]
        expected = np.asarray(floats.pass_filter(time=(2, 20)).data)
        bound = 1e-12 * np.abs(expected).max()
        np.testing.assert_allclose(got, expected, rtol=0, atol=bound)

    @pytest.mark.parametrize("corners", [1, 2, 3, 7])
    @pytest.mark.parametrize("zerophase", [True, False])
    @pytest.mark.parametrize("band", BANDS)
    def test_options(self, corners, zerophase, band):
        """Orders odd and even, once forward or forward and back."""
        call = _called("pass_filter", corners=corners, zerophase=zerophase, time=band)
        _check(call, _patch())

    @pytest.mark.parametrize(
        "shape, dims",
        [
            ((400,), ("time",)),
            ((400, 3), ("time", "distance")),
            ((2, 400, 3), ("shot", "time", "distance")),
            ((70, 300), ("distance", "time")),
            ((0, 400), ("distance", "time")),
        ],
    )
    @pytest.mark.parametrize("dtype", FLOATS)
    def test_shapes(self, shape, dims, dtype):
        """Any number of dimensions, the filtered one anywhere, and no lanes."""
        _check(_called("pass_filter", time=(2, 20)), _patch(shape, dtype, dims=dims))

    def test_either_axis(self):
        """Along the other dimension, a wavenumber band, and transposed."""
        patch = _patch((60, 50))
        for held in (patch, patch.transpose()):
            _check(_called("pass_filter", distance=(0.02, 0.2)), held)

    @pytest.mark.parametrize("corners", [1, 2, 4, 5])
    @pytest.mark.parametrize("band", [(None, 0.005), (0.005, None), (0.005, 0.01)])
    def test_corners_near_zero(self, corners, band):
        """At a ten-thousandth of the Nyquist frequency the same sections
        differ by more in what they make, as rounding a coefficient does.
        """
        _check(_called("pass_filter", corners=corners, time=band), _patch(), 1e-9)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"time": (1 * q("Hz"), 10 * q("Hz"))},
            {"time": (0.1 * q("s"), 1 * q("s"))},
            {"time": (..., 0.5 * q("s"))},
            {"time": (20 * q("ms"), None)},
            {"time": (None, 0.01 * q("kHz"))},
            {"distance": (30 * q("ft"), 200.0 * q("ft"))},
            {"distance": (0.1 * q("1/m"), None)},
        ],
    )
    def test_units(self, kwargs):
        """Limits with units, periods and wavelengths among them."""
        kwargs = {
            dim: tuple(None if x is ... else x for x in band)
            for dim, band in kwargs.items()
        }
        _check(_called("pass_filter", **kwargs), _patch((60, 400)))

    @pytest.mark.parametrize("zerophase", [True, False])
    @pytest.mark.parametrize("dtype", FLOATS)
    def test_not_finite(self, dtype, zerophase):
        """A NaN or infinity reaches what scipy's recurrence makes of it."""
        patch = _patch((4, 400), dtype)
        data = np.array(patch.data)
        data[0, 100], data[1, 3], data[2, 399] = np.nan, np.inf, -np.inf
        _check(
            _called("pass_filter", zerophase=zerophase, time=(2, 20)),
            patch.new(data=data),
        )

    def test_a_nan_limit_is_open(self):
        """As dascore reads it, but in the history and id as given."""
        nan = float("nan")
        _check(_called("pass_filter", time=(nan, 10.0)), _patch())
        band = (10 * q("Hz"), nan * q("Hz"))
        _check(_called("pass_filter", time=band), _patch())

    def test_the_shortest_lane(self):
        """One sample past the extension runs, and the extension is refused."""
        call = _called("pass_filter", time=(None, 10))
        for n in (15, 16):
            _check(call, _patch((2, n)))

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

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"tim": (1, 10)},
            {"time": (10, 1)},
            {"time": (-1, 10)},
            {"time": (1.5, 51.0)},
            {"time": (0, 10)},
            {"time": (None, 50.0)},
            {"time": (float("nan"), None)},
            {"time": (1, float("inf"))},
            {"time": (1 * q("Hz"), 10 * q("kHz"))},
            {"time": (1 * q("Hz"), 10)},
            {"time": (float("nan"), 10 * q("Hz"))},
            {"time": (float("nan") * q("Hz"), 10)},
            {"time": (float("nan") * q("Hz"), None)},
            {"time": (None, float("inf") * q("0 Hz"))},
            {"time": (float("inf") * q("0 Hz"), float("inf") * q("0 Hz"))},
            {"time": (1 * q("m"), None)},
            {"time": (q("1.0"), None)},
            {"time": (0 * q("s"), 1 * q("s"))},
            {"shot": (1 * q("m"), None)},
            {"time": (1, 10), "corners": 40},
        ],
    )
    def test_refusals(self, kwargs):
        """Each refusal has dascore's class and message."""
        patch = _patch((4, 30, 200), dims=("shot", "distance", "time"))
        _check(_called("pass_filter", **kwargs), patch)

    def test_uneven_labels(self):
        """Labels on no grid, or on several, are refused naming the fix."""
        patch = _patch((3, 400))
        call = _called("pass_filter", time=(1, 10))
        times = np.array(patch.get_array("time"))
        times[200:] += np.timedelta64(1, "s")
        _check(call, patch.update_coords(time=times))
        _check(call, patch.update_coords(time=times + np.arange(400) ** 2))
        _check(call, patch.update_coords(time=_time(400, -10_000_000)))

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

    @pytest.mark.parametrize("dtype", FLOATS)
    @pytest.mark.parametrize("quality", [0.5, 2, 30.0])
    def test_dtypes(self, dtype, quality):
        """Along either axis and both, the second on the first's float64."""
        patch = _patch((60, 400), dtype)
        for held in (patch, patch.transpose()):
            _check(_called("notch_filter", q=quality, time=12.0), held)
            _check(_called("notch_filter", q=quality, distance=0.1), held)
            both = {"distance": 0.1, "time": 12.0}
            _check(_called("notch_filter", q=quality, **both), held)

    @pytest.mark.parametrize("dtype", INTS)
    def test_integers_are_filtered_as_float64(self, dtype):
        """As `pass_filter` filters them (DASDAE/dasrust#24)."""
        patch = _patch(dtype=dtype)
        floats = patch.new(data=np.asarray(patch.data).astype("float64"))
        got = RUST.notch_filter(patch, q=2.0, time=20.0)["data"]
        expected = np.asarray(floats.notch_filter(q=2.0, time=20.0).data)
        np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-9)

    @pytest.mark.parametrize(
        "notches",
        [
            {"time": 20 * q("Hz")},
            {"time": 0.02 * q("kHz")},
            {"time": 50 * q("ms")},
            {"distance": 25.0 * q("ft")},
            {"distance": 0.1 * q("1/m"), "time": 5},
        ],
    )
    def test_units(self, notches):
        """Frequencies, periods and wavelengths."""
        _check(_called("notch_filter", q=3.0, **notches), _patch((60, 400)))

    @pytest.mark.parametrize("shape", [(2, 10), (2, 9), (0, 400), (1, 400)])
    def test_shapes(self, shape):
        """The shortest lane, one too short, and no lanes."""
        _check(_called("notch_filter", q=2.0, time=20.0), _patch(shape))
        _check(_called("notch_filter", q=2.0, time=0), _patch(shape))

    @pytest.mark.parametrize("dtype", FLOATS)
    def test_not_finite(self, dtype):
        """A NaN or infinity reaches what scipy's recurrence makes of it."""
        patch = _patch((4, 400), dtype)
        data = np.array(patch.data)
        data[0, 100], data[1, 3], data[2, 399] = np.nan, np.inf, -np.inf
        _check(_called("notch_filter", q=2.0, time=20.0), patch.new(data=data))

    @pytest.mark.parametrize(
        "kwargs",
        [
            {},
            {"tim": 10.0},
            {"tim": 1 * q("Hz")},
            {"tim": 10.0, "time": 10.0},
            {"time": 50.0},
            {"time": 50.1},
            {"time": -1.0},
            {"time": 0.0},
            {"time": 10.0, "q": 0.0},
            {"time": 10 * q("m")},
            {"time": q("10")},
            {"time": 0 * q("s")},
            {"shot": 0.1 * q("1/m")},
        ],
    )
    def test_refusals(self, kwargs):
        """Each refusal has dascore's class and message."""
        patch = _patch((12, 30, 200), dims=("shot", "distance", "time"))
        _check(_called("notch_filter", **{"q": 2.0, **kwargs}), patch)

    def test_uneven_labels(self):
        """Labels on no grid are refused naming the fix."""
        patch = _patch((3, 400))
        times = np.array(patch.get_array("time")) + np.arange(400) ** 2
        _check(
            _called("notch_filter", q=2.0, time=10.0), patch.update_coords(time=times)
        )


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


def _transposed(patch):
    """The patch transposed, its data copied in C order, as the test hook
    copies them: the order numpy sums samples in is their order in memory.
    """
    patch = patch.transpose()
    return patch.new(data=np.ascontiguousarray(patch.data))


def _uneven(patch, dim="time"):
    """The patch with labels along `dim` on no grid."""
    labels = np.array(patch.get_array(dim))
    later = np.arange(len(labels)) ** 2
    if labels.dtype.kind == "M":
        later = later * np.timedelta64(1, "ms")
    return patch.update_coords(**{dim: labels + later})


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


SHAPES = [
    ((400,), ("time",)),
    ((400, 3), ("time", "distance")),
    ((2, 400, 3), ("shot", "time", "distance")),
    ((0, 400), ("distance", "time")),
    ((4, 1), ("distance", "time")),
]


class TestDetrend:
    """`detrend`, a line within the engine's bound of scipy's fit."""

    @staticmethod
    def _check(call, patch):
        """The line fitted in closed form (docs/deviations.md)."""
        held = np.abs(np.asarray(patch.data, "float64"))
        largest = held.max(where=np.isfinite(held), initial=0)

        def same(got, expected):
            bound = 16 * np.finfo(expected.dtype).eps * largest
            np.testing.assert_allclose(got, expected, rtol=0, atol=bound)

        rust, python = _both(call, patch)
        _assert_same(rust, python, same)
        _refused_alike(rust, python)

    @pytest.mark.parametrize("kind", ["linear", "constant"])
    @pytest.mark.parametrize("dtype", (*FLOATS, *INTS))
    def test_dtypes(self, dtype, kind):
        """Each dtype, either axis."""
        patch = _patch(dtype=dtype)
        self._check(_called("detrend", "time", type=kind), patch)
        self._check(_called("detrend", "distance", type=kind), patch)

    @pytest.mark.parametrize("shape, dims", [s for s in SHAPES if 0 not in s[0]])
    def test_shapes(self, shape, dims):
        """The default trend, of any lane."""
        self._check(_called("detrend", "time"), _patch(shape, dims=dims))

    @pytest.mark.parametrize("kind", ["linear", "constant"])
    @pytest.mark.parametrize("dtype", FLOATS)
    def test_missing_samples(self, dtype, kind):
        """NaN is left out of the fit."""
        for patch in (_patch(dtype=dtype), _patch((4, 1), dtype), _patch((3, 2))):
            self._check(_called("detrend", "time", type=kind), _holed(patch))

    @pytest.mark.parametrize("kind", ["linear", "constant"])
    def test_long_lanes_missing_samples(self, kind):
        """Summed in numpy's order, so as near where rounding adds up."""
        flat = _patch((2, 10_000)).new(data=np.full((2, 10_000), 0.1))
        patch = _with(flat, ((0, 0), np.nan))
        for held in (patch, _transposed(patch)):
            self._check(_called("detrend", "time", type=kind), held)

    def test_a_mean_in_float64(self):
        """The mean of float32 samples is taken in float64 where one is
        missing.
        """
        patch = _patch((2, 4), "float32")
        data = [[1e6, 1e6 + 0.125, 1e6 + 0.125, np.nan], [np.nan, 1e38, 2e38, 1e38]]
        patch = patch.new(data=np.array(data, "float32"))
        _exact(_called("detrend", "time", type="constant"), patch)

    def test_infinity(self):
        """A line has no fit to one, unless dascore fits the lanes itself."""
        patch = _with(_patch(), ((1, 5), np.inf))
        for kind in ("linear", "constant"):
            self._check(_called("detrend", "time", type=kind), patch)
        self._check(_called("detrend", "time"), _with(patch, ((0, 0), np.nan)))

    @pytest.mark.parametrize("shape", [(0, 400), (3, 0)])
    def test_no_samples(self, shape):
        """Nothing is fitted to none, where scipy's solver may raise."""
        out = RUST.detrend(_patch(shape), "time")
        assert out["data"].shape == shape

    def test_refusals(self):
        """A dimension the patch has not."""
        self._check(_called("detrend", "tim"), _patch())


class TestLevels:
    """`demean`, `standardize` and `normalize`, bit for bit."""

    CALLS = (
        _called("demean", "time"),
        _called("demean", "distance"),
        _called("standardize", "time"),
        _called("standardize", "distance"),
        _called("normalize", "time"),
        _called("normalize", "distance", norm="l1"),
        _called("normalize", "time", norm="max"),
        _called("normalize", "time", norm="bit"),
    )

    @pytest.mark.parametrize("call", CALLS)
    @pytest.mark.parametrize("dtype", (*FLOATS, "int16", "uint8"))
    def test_dtypes(self, call, dtype):
        """Each dtype, whole, with samples missing, and transposed."""
        patch = _patch(dtype=dtype)
        for held in (patch, _transposed(patch), _patch((2, 1), dtype)):
            _exact(call, held.update_attrs(data_type="velocity"))
        if dtype in FLOATS:
            _exact(call, _holed(patch))
            _exact(call, _transposed(_holed(patch)))

    @pytest.mark.parametrize("call", CALLS)
    def test_a_flat_or_infinite_trace(self, call):
        """A norm or a deviation of zero, and one of infinity."""
        _exact(call, _with(_patch(), (0, 0), ((1, 4), -np.inf)))

    @pytest.mark.parametrize("norm", ["l1", "l2", "max"])
    @pytest.mark.parametrize("dtype", (*FLOATS, "int32"))
    @pytest.mark.parametrize(
        "window", [0.5, 0.1 * q("s"), 20 * q("ms"), 10 * q("percent"), 3.99]
    )
    def test_windows(self, norm, dtype, window):
        """Gain control over windows of a length."""
        call = _called("normalize", "time", norm=norm, window=window)
        _exact(call, _patch(dtype=dtype))
        if dtype in FLOATS:
            _exact(call, _holed(_patch(dtype=dtype)))

    @pytest.mark.parametrize("window", [1, 5, 399, 401, 1201])
    def test_windows_of_samples(self, window):
        """Counted windows, longer than the trace too, on any labels."""
        call = _called("normalize", "time", window=window, samples=True)
        _exact(call, _patch())
        _exact(call, _uneven(_patch()))

    def test_a_window_past_the_samples(self):
        """The largest of more samples than a trace has is refused."""
        call = _called("normalize", "time", norm="max", window=401, samples=True)
        _exact(call, _patch())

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

    @pytest.mark.parametrize("norm", ["l1", "l2", "max"])
    @pytest.mark.parametrize("shape", [(3, 0), (0, 400)])
    def test_no_samples(self, shape, norm):
        """None have no largest."""
        _exact(_called("normalize", "time", norm=norm), _patch(shape))

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"window": float("inf"), "samples": True},
            {"window": float("nan"), "samples": True},
            {"norm": "bit", "window": 3},
            {"window": 4, "samples": True},
            {"window": 0, "samples": True},
            {"window": 0},
            {"window": -1.0},
            {"window": 10.0},
            {"window": 4.0},
            {"window": 1 * q("m")},
            {"window": 5 * q("s"), "samples": True},
            {"window": q("1")},
        ],
    )
    def test_refusals(self, kwargs):
        """Windows that are none, even, or too long."""
        _exact(_called("normalize", "time", **kwargs), _patch())
        _exact(_called("normalize", "distance", window=0), _patch())

    def test_uneven_labels_span_no_window(self):
        """A length is no count of samples there."""
        _exact(_called("normalize", "time", window=0.5), _uneven(_patch()))

    @pytest.mark.parametrize("name", ["demean", "standardize", "normalize"])
    def test_an_unknown_dimension(self, name):
        """Refused naming the dimensions."""
        _exact(_called(name, "tim"), _patch())


class TestTaper:
    """`taper`, its windows within rounding of scipy's."""

    # dascore's window types but `cos` and `ramp`, other names of two of these
    WINDOWS = (
        "barthann",
        "bartlett",
        "blackman",
        "blackmanharris",
        "bohman",
        "boxcar",
        "hamming",
        "hann",
        "nuttall",
        "parzen",
        "triang",
    )

    @pytest.mark.parametrize("name", WINDOWS)
    def test_windows_are_scipys(self, name):
        """Symmetric windows of a few samples and many."""
        for size in (1, 2, 3, 4, 5, 10, 101, 1000):
            got = np.array(RUST.window(name, size))
            expected = get_window(name, size, fftbins=False)
            np.testing.assert_allclose(got, expected, atol=3e-15, rtol=0)

    @pytest.mark.parametrize("name", WINDOWS)
    def test_window_types(self, name):
        """Each window's edge at both ends."""
        _check(_called("taper", window_type=name, time=0.1), _patch())

    @pytest.mark.parametrize("dtype", (*FLOATS, "int16"))
    @pytest.mark.parametrize(
        "edges",
        [
            0.05,
            0.0,
            0.5,
            (0.1, 0.25),
            (0.1, None),
            (None, 0.1),
            1 * q("s"),
            0.333 * q("s"),
            (250 * q("ms"), 1.5 * q("s")),
            (20 * q("percent"), 12 * q("percent")),
            (0.1, 1 * q("s")),
            q("1"),
        ],
    )
    def test_edges(self, dtype, edges):
        """Fractions, lengths and percents of the dimension."""
        _check(_called("taper", time=edges), _patch(dtype=dtype))

    def test_other_labels(self):
        """Along distances, reversed ones, and labels on no grid."""
        patch = _patch((60, 50))
        call = _called("taper", distance=(0.1, 15 * q("m")))
        for held in (patch, patch.transpose(), _uneven(patch, "distance")):
            _check(call, held)
        labels = np.asarray(patch.get_array("distance"))[::-1]
        _check(call, patch.update_coords(distance=labels))

    def test_missing_samples(self):
        """NaN stays where it is."""
        _check(_called("taper", time=0.2), _holed(_patch()))

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"tim": 0.1},
            {"time": 1.5},
            {"time": 0.7},
            {"time": (0.6, 0.6)},
            {"time": 30 * q("s")},
            {"time": 3 * q("m")},
            {"time": -0.1},
            {"time": (float("nan"), 0.1)},
        ],
    )
    def test_refusals(self, kwargs):
        """Tapers too long, overlapping, or of another kind."""
        _check(_called("taper", **kwargs), _patch())

    def test_shuffled_labels(self):
        """Labels in no order have no ends (docs/deviations.md)."""
        labels = np.array([4.0, 0.0, 2.0])
        with pytest.raises(CoordError, match="not sorted"):
            RUST.taper(_patch().update_coords(distance=labels), distance=0.1)

    def test_segments(self):
        """A gap along the dimension is refused."""
        times = np.array(_patch().get_array("time"))
        times[200:] += np.timedelta64(1, "s")
        _check(_called("taper", time=0.1), _patch().update_coords(time=times))


class TestCalculus:
    """`differentiate` and `integrate`, bit for bit."""

    UNITS = (
        *("m/s", "m", "strain", "rad", "1/s", None, "counts", "s"),
        # a scale, as SEG-Y headers state one
        *("11600 nm/m/s", "10 m", "1e-9/s", "2 m/m", "1.0 m", "10 m**0.33333333333"),
    )
    KINDS = ("velocity", "strain_rate", "displacement", "acceleration", "", "phase")

    @pytest.mark.parametrize("dim", [("time",), (), ("distance", "time")])
    def test_a_tuple_of_dims(self, dim):
        """One dimension in a tuple is told from one by name, and none in one
        from all of them.
        """
        patch = _patch((5, 30)).update_attrs(data_type="velocity", data_units="m/s")
        for call in (
            _called("differentiate", dim),
            _called("integrate", dim),
            _called("integrate", dim, definite=True),
        ):
            _exact(call, patch)

    def test_whole_labels(self):
        """Their mean, summed a buffer at a time as numpy sums it."""
        patch = _patch((2, 10_000))
        for dtype in ("int64", "uint64", "int16"):
            first = 10**16 if dtype.endswith("64") else -5000
            labels = first + np.arange(10_000, dtype=dtype)
            held = patch.update_coords(time=labels.astype(dtype))
            _exact(_called("integrate", "time", definite=True), held)

    def test_fine_labels(self):
        """Uneven times a nanosecond is too coarse for."""
        patch = _patch((2, 4))
        for unit in ("ps", "ns", "us", "s", "h"):
            labels = np.array([0, 2, 5, 9], f"datetime64[{unit}]")
            held = patch.update_coords(time=labels)
            _exact(_called("integrate", "time"), held)
            _exact(_called("differentiate", "time"), held)

    @pytest.mark.parametrize("dim", ["time", "distance", ("time", "distance"), None])
    @pytest.mark.parametrize("dtype", (*FLOATS, "int16"))
    def test_dims(self, dim, dtype):
        """Along either dimension and both, samples missing too."""
        patch = _patch((5, 300), dtype)
        calls = [
            _called("differentiate", dim),
            _called("integrate", dim),
            _called("integrate", dim, definite=True),
        ]
        for call in calls:
            for held in (patch, _transposed(patch), _uneven(patch)):
                _exact(call, held)
            _exact(call, _uneven(patch, "distance"))
            if dtype in FLOATS:
                _exact(call, _holed(patch))
                _exact(call, _uneven(_holed(patch)))

    @pytest.mark.parametrize("step", [0, 1, 2, 3, 7])
    @pytest.mark.parametrize("dtype", FLOATS)
    def test_steps(self, step, dtype):
        """Differences of samples further apart."""
        call = _called("differentiate", "time", step=step)
        _exact(call, _patch((3, 50), dtype))
        _exact(call, _uneven(_patch((3, 50), dtype)))

    @pytest.mark.parametrize("units", UNITS)
    @pytest.mark.parametrize("dim", ["time", "distance", None])
    def test_units(self, units, dim):
        """The data units over the dimension's, and times them."""
        patch = _patch((4, 30)).update_attrs(data_units=units)
        for along in ("m", "100 m"):
            held = patch.set_units(time="s", distance=along)
            _exact(_called("differentiate", dim), held)
            _exact(_called("integrate", dim), held)

    @pytest.mark.parametrize("units", ["°C", "dB"])
    def test_units_left_to_pint(self, units):
        """Those of an offset and a logarithm (docs/deviations.md)."""
        patch = _patch((4, 30)).update_attrs(data_units=units)
        for name in ("differentiate", "integrate"):
            with pytest.raises(ValueError, match="dascore is needed"):
                getattr(RUST, name)(patch, "time")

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

    def test_infinity(self):
        """An infinity reaches what numpy makes of it."""
        infinite = (((0, 5), np.inf), ((1, 7), np.inf), ((1, 8), -np.inf))
        patch = _with(_patch(), *infinite)
        for call in (_called("differentiate", "time"), _called("integrate", "time")):
            _exact(call, patch)
        _exact(_called("integrate", "time", definite=True), patch)

    def test_riders(self):
        """What rides a dimension integrated away goes with it."""
        patch = _patch((4, 30))
        patch = patch.update_coords(
            quality=("time", np.arange(30)), depth=("distance", np.arange(4.0))
        )
        _exact(_called("integrate", "time", definite=True), patch)
        _exact(_called("integrate", "time"), patch)

    @pytest.mark.parametrize("name", ["differentiate", "integrate"])
    def test_refusals(self, name):
        """Gaps, labels in no order, unknown dimensions, too few samples."""
        patch = _patch((4, 30))
        times = np.array(patch.get_array("time"))
        shuffled = patch.update_coords(time=np.random.default_rng(0).permutation(times))
        _exact(_called(name, "time"), shuffled)
        times[20:] += np.timedelta64(1, "s")
        _exact(_called(name, "time"), patch.update_coords(time=times))
        _exact(_called(name, "tim"), patch)
        _exact(_called(name, "time"), _patch((4, 2)))

    def test_step_refusals(self):
        """A step along two dimensions, and one past the samples."""
        _exact(_called("differentiate", None, step=2), _patch())
        _exact(_called("differentiate", "time", step=20), _patch((4, 59)))
        _exact(_called("differentiate", "time", step=6148914691236517206), _patch())

    @pytest.mark.parametrize("name", ["differentiate", "integrate"])
    def test_text_labels(self, name):
        """Text is not read as numbers (docs/deviations.md)."""
        patch = _patch().update_coords(distance=np.array(["0", "1", "2"]))
        with pytest.raises(TypeError, match="no numbers"):
            getattr(RUST, name)(patch, "distance")

    def test_one_label(self):
        """Labels of no difference, which numpy looks for first."""
        patch = _patch((4, 3))
        _exact(_called("differentiate", "time", step=3), _uneven(patch))
        one = _patch((4, 1)).update_coords(time=np.array([0]))
        _exact(_called("differentiate", "time"), one)


class TestDecimate:
    """`decimate`, by either filter against aliasing and by none. scipy
    filters float32 samples in float32, the Rust API in float64.
    """

    FILTERS = ("iir", "fir", None)

    @staticmethod
    def _check(call, patch):
        """The samples are those of the same patch in float64."""
        doubled = patch.new(data=np.asarray(patch.data).astype("float64"))
        expected = np.asarray(call(None, doubled).data)
        _check_with(expected, call, patch, 1e-12, 2e-7)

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

    @pytest.mark.parametrize("kind", FILTERS)
    @pytest.mark.parametrize("dtype", FLOATS)
    def test_dtypes(self, dtype, kind):
        """Along either axis."""
        patch = _patch((60, 400), dtype)
        for held in (patch, _transposed(patch)):
            for factor in ({"time": 4}, {"distance": 2}):
                self._check(_called("decimate", filter_type=kind, **factor), held)

    @pytest.mark.parametrize("dtype", INTS)
    def test_integers(self, dtype):
        """Kept where nothing filters, and filtered as float64
        (DASDAE/dasrust#24).
        """
        patch = _patch(dtype=dtype)
        _exact(_called("decimate", filter_type=None, time=4), patch)
        floats = patch.new(data=np.asarray(patch.data).astype("float64"))
        for kind in ("iir", "fir"):
            got = RUST.decimate(patch, filter_type=kind, time=4)["data"]
            expected = np.asarray(floats.decimate(filter_type=kind, time=4).data)
            np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-9)

    @pytest.mark.parametrize("kind", FILTERS)
    @pytest.mark.parametrize("factor", [1, 2, 3, 7, 10, 399, 400, 1000])
    def test_factors(self, factor, kind):
        """Lengths the factor divides and does not, and past the length."""
        _check(_called("decimate", filter_type=kind, time=factor), _patch(), 1e-10)

    @pytest.mark.parametrize("kind", FILTERS)
    @pytest.mark.parametrize(
        "shape, dims",
        [*SHAPES, ((3, 0), ("distance", "time")), ((3, 27), ("distance", "time"))],
    )
    def test_shapes(self, shape, dims, kind):
        """Any axis, and lanes too short to extend, which are refused."""
        _check(_called("decimate", filter_type=kind, time=2), _patch(shape, dims=dims))

    @pytest.mark.parametrize("kind", ["iir", None])
    @pytest.mark.parametrize("dtype", FLOATS)
    def test_not_finite(self, dtype, kind):
        """A NaN or infinity reaches what scipy makes of it."""
        values = (((0, 100), np.nan), ((1, 3), np.inf), ((2, 399), -np.inf))
        patch = _with(_patch((4, 400), dtype), *values)
        self._check(_called("decimate", filter_type=kind, time=4), patch)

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

    @pytest.mark.parametrize("kind", FILTERS)
    def test_coordinates(self, kind):
        """What rides the dimension is taken with it, but the bounds of its
        cells where the samples are filtered; labels of no grid, and gaps.
        """
        patch = _riding(_patch((3, 400)))
        call = _called("decimate", filter_type=kind, time=5)
        _check(call, patch)
        _check(call, _uneven(patch))
        times = np.array(patch.get_array("time"))
        times[200:] += np.timedelta64(1, "s")
        _check(call, patch.update_coords(time=times))

    @pytest.mark.parametrize("factor", [2, 20, 200])
    def test_weights_over_single_samples(self, factor):
        """Samples of one sign, over which scipy's rounding grows with the
        weights it sums (docs/deviations.md).
        """
        patch = _patch((2, 4001), "float32")
        patch = patch.new(data=np.ones(patch.shape, "float32"))
        bound = 5 * np.finfo("float32").eps * (20 * factor + 1) ** 0.5
        _check(_called("decimate", filter_type="fir", time=factor), patch, single=bound)

    @pytest.mark.parametrize("factor", [4, 10, 100])
    def test_single_samples_are_filtered_in_float64(self, factor):
        """Those of an offset far over the signal too, which scipy's float32
        sections lose it under (docs/deviations.md).
        """
        noise = np.random.default_rng(1).normal(1000, 1, (1, 50_000))
        patch = _patch((1, 50_000)).new(data=noise.astype("float32"))
        doubled = patch.new(data=np.asarray(patch.data).astype("float64"))
        got = RUST.decimate(patch, time=factor)["data"]
        expected = np.asarray(doubled.decimate(time=factor).data)
        assert got.dtype == np.float32
        np.testing.assert_allclose(got, expected, rtol=1e-7, atol=0)
        python = np.asarray(patch.decimate(time=factor).data)
        assert abs(python - expected).max() > 10 * abs(got - expected).max()

    @pytest.mark.parametrize("kind", FILTERS)
    @pytest.mark.parametrize("kwargs", [{"tim": 2}, {"time": 0}])
    def test_refusals(self, kwargs, kind):
        """Another dimension, and no factor."""
        _check(_called("decimate", filter_type=kind, **kwargs), _patch())

    def test_a_factor_past_an_index(self):
        """Refused, and not read as a negative one."""
        with pytest.raises(OverflowError, match="too large"):
            RUST.decimate(_patch(), filter_type=None, time=2**63)


class TestInterpolate:
    """`interpolate`, linear, bit for bit; along times, the bits of the same
    samples at times counted from the first (docs/deviations.md).
    """

    TIME = np.datetime64("2023-01-01", "ns")

    @staticmethod
    def _timed(positions, patch):
        """As `_exact`, the samples those the Python patch gives where its
        times count from the first label.
        """
        labels = np.array(patch.get_array("time"))
        counted = patch.update_coords(time=labels - labels[0])
        at = None if positions is None else positions - labels[0]
        expected = np.asarray(counted.interpolate(time=at).data)
        _check_with(expected, _called("interpolate", time=positions), patch)

    @pytest.mark.parametrize("step", [10_000_000, 1_000_000, 100_000, 1_000])
    def test_the_samples_at_their_own_times(self, step):
        """Are the samples, and halfway the mean of the two beside, in 2023
        and for any rate: dascore's are rounded by up to 128 ns.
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
        python = np.asarray(patch.interpolate(time=middle).data)
        assert abs(python - mean).max() > 1e-7

    @pytest.mark.parametrize("dtype", (*FLOATS, *INTS))
    def test_dtypes(self, dtype):
        """Along either axis, between the samples and past both ends."""
        patch = _patch((6, 50), dtype)
        times = self.TIME + np.arange(-30, 530, 7) * np.timedelta64(1, "ms")
        for held in (patch, _transposed(patch)):
            self._timed(times, held)
            _exact(_called("interpolate", distance=np.array([-1, 0, 2.5, 12.0])), held)

    @pytest.mark.parametrize("count", [0, 1, 2, 3, 10, 11, 300])
    def test_the_history_shows_positions_as_numpy_prints_them(self, count):
        """Times, floats far apart and near, and whole numbers."""
        rng = np.random.default_rng(count)
        steps = np.cumsum(rng.integers(1, 10**8, count))
        self._timed(self.TIME + steps, _patch())
        spans = _patch((6, 5)).update_coords(distance=np.arange(6).astype("m8[s]"))
        between = steps.astype("m8[ns]")
        _exact(_called("interpolate", distance=between), spans)
        for scale in (1, 1e-6, 1e9):
            labels = np.sort(rng.uniform(-1, 1, count)) * scale
            _exact(_called("interpolate", distance=labels), _patch((6, 5)))
        _exact(_called("interpolate", distance=np.arange(count) - 2), _patch((6, 5)))

    @pytest.mark.parametrize("dim", ["time", "distance"])
    def test_an_even_grid(self, dim):
        """No positions: as many, evenly spaced, from labels on no grid, in
        no order, and falling.
        """
        patch = _uneven(_patch((6, 50)), dim)
        labels = np.array(patch.get_array(dim))
        mixed = np.random.default_rng(1).permutation(labels)
        for held in (
            patch,
            _patch((6, 50)),
            patch.update_coords(**{dim: labels[::-1]}),
            patch.update_coords(**{dim: mixed}),
        ):
            if dim == "time":
                self._timed(None, held)
            else:
                _exact(_called("interpolate", distance=None), held)

    @pytest.mark.parametrize("dtype", FLOATS)
    def test_not_finite(self, dtype):
        """A sample not finite reaches the positions beside it."""
        patch = _with(_patch((4, 50), dtype), ((0, 5), np.nan), ((1, 7), np.inf))
        times = self.TIME + np.arange(0, 480, 7) * np.timedelta64(1, "ms")
        self._timed(times, patch)

    @pytest.mark.parametrize("positions", [None, np.array([1.0, 2.5, 7.0, 30.0])])
    def test_coordinates(self, positions):
        """Numbers riding the dimension are interpolated, all else is left
        out, and an even dimension snapped within a thousandth.
        """
        patch = _riding(_patch((6, 40), dims=("distance", "shot")), "distance")
        _exact(_called("interpolate", distance=positions), patch)
        near = np.arange(5) + np.array([0, 1e-5, 0, -1e-5, 0])
        _exact(_called("interpolate", distance=near), patch)

    def test_shapes(self):
        """No lanes, and one dimension."""
        times = self.TIME + np.arange(5) * np.timedelta64(15, "ms")
        self._timed(times, _patch((0, 40)))
        self._timed(times, _patch((40,), dims=("time",)))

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
# and transforms longer than fit.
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


many, long = noise(60_000, 1000), noise(1, 10**6)
rust.correlate(noise(80, 1000), distance=None)
limit = held() + 1_300_000_000
resource.setrlimit(resource.RLIMIT_AS, (limit, resource.RLIM_INFINITY))
for call in (
    lambda: rust.correlate(many, distance=0, samples=True),
    lambda: rust.stft(long, time=8, samples=True, nfft=150_000_000),
):
    try:
        call()
    except MemoryError as error:
        print(error)
"""


class TestResample:
    """`resample` by a period, a frequency and a number of samples, float32
    samples transformed in float32 along any axis. Where dascore cuts a time
    step or a label to what it holds, the result is compared with the answer
    worked out in whole numbers, not with dascore's (docs/deviations.md).
    """

    @staticmethod
    def _check(call, patch):
        _check(call, patch, single=2e-6)

    @staticmethod
    def _truly(kwargs, patch, period=None, step=Fraction(10_000_000)):
        """The labels exact to the nanosecond, the samples scipy's, on the
        line between two beside for a `period` they do not fit, and all else
        the Python patch's. `period` and `step`, the patch's, are in
        nanoseconds.
        """
        rust = run(_called("resample", **kwargs), RUST, patch)
        assert rust.error is None, rust.error
        rust = rust.value
        times, axis = patch.get_array("time"), patch.dims.index("time")
        length = len(times)
        made = length * step / period if period else kwargs["time"]
        num = round(made)
        every = step * length / num
        ticks = [k * every.numerator // every.denominator for k in range(num)]
        expected = resample(np.asarray(patch.data), num, axis=axis)
        if made != num:
            at = np.arange(-((num - 1) * every // -period))
            at = at * period.numerator // period.denominator
            expected = interp1d(ticks, expected, axis=axis)(at)
            ticks = at
        ticks = np.array(ticks, "int64")
        held = rust["coords"]["time"]["values"]
        assert held.dtype == "datetime64[ns]"
        np.testing.assert_array_equal(held, times[0] + ticks.astype("m8[ns]"))
        assert rust["data"].dtype == patch.data.dtype
        _close(1e-12, 2e-6)(rust["data"], expected.astype(rust["data"].dtype))
        python = patch.resample(**kwargs)
        assert list(rust["coords"]) == list(python.coords.coord_map)
        for key, value in python.attrs.model_dump().items():
            assert rust["attrs"][key] == value or value != value, key

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"time": 0.02},
            {"time": 0.005},
            {"time": 1},
            {"time": 50 * q("Hz")},
            {"time": 20 * q("ms")},
            {"time": 400, "samples": True},
            {"time": 800, "samples": True},
            {"distance": 10.5, "samples": True},
            {"distance": 5.0},
            {"distance": 1.3},
            {"distance": 3},
            {"distance": 10 * q("ft")},
            {"distance": 0.1 * q("1/m")},
            {"distance": 17, "samples": True},
            {"distance": 96.0},
        ],
    )
    @pytest.mark.parametrize("dtype", FLOATS)
    def test_periods(self, kwargs, dtype):
        """Down and up, exact and interpolated, along either axis."""
        patch = _patch((60, 400), dtype)
        for held in (patch, _transposed(patch)):
            self._check(_called("resample", **kwargs), held)

    @pytest.mark.parametrize(
        "kwargs, period",
        [
            ({"time": 0.02}, Fraction(20_000_000)),
            ({"time": 0.013}, Fraction(13_000_000)),
            ({"time": 0.0071}, Fraction(7_100_000)),
            ({"time": 0.012312312}, Fraction(12_312_312)),
            ({"time": 33.0 * q("Hz")}, Fraction(10**9, 33)),
            ({"time": 30 * q("Hz")}, Fraction(10**9, 30)),
            ({"time": 150, "samples": True}, None),
            ({"time": 801, "samples": True}, None),
        ],
    )
    @pytest.mark.parametrize("dtype", FLOATS)
    def test_times(self, kwargs, period, dtype):
        """Periods, and steps, of no whole nanosecond or between two numbers
        of samples.
        """
        patch = _patch((60, 400), dtype)
        for held in (patch, _transposed(patch)):
            self._truly(kwargs, held, period)
        for rate in (300, 1024):
            start = np.datetime64("2023-01-01", "ns")
            times = dasrust.get_coord(start=start, step=(1, rate), shape=(400,))
            held = patch.update_coords(time=times)
            self._truly(kwargs, held, period, Fraction(10**9, rate))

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
        new label: dascore's are up to a sample off by the end.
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
        """Is that of a long record too, where dascore gives the nearest
        step that fits the record.
        """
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

    @pytest.mark.parametrize("dtype", INTS)
    def test_integers(self, dtype):
        """As float64."""
        self._check(_called("resample", time=0.02), _patch(dtype=dtype))

    @pytest.mark.parametrize("shape, dims", [s for s in SHAPES if 1 not in s[0]])
    def test_shapes(self, shape, dims):
        """Any axis, and no lanes."""
        self._check(_called("resample", time=0.02), _patch(shape, dims=dims))
        if 0 not in shape:
            period = Fraction(13_000_000)
            self._truly({"time": 0.013}, _patch(shape, dims=dims), period)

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
        """It has no period."""
        rust, python = _both(_called("resample", time=0.013), _patch((4, 1)))
        assert type(rust.error) is type(python.error) is IndexError

    @pytest.mark.parametrize("dtype", FLOATS)
    def test_not_finite(self, dtype):
        """A sample not finite leaves none of its lane finite, as with
        dascore, and makes it NaN (docs/deviations.md).
        """
        patch = _with(_patch((4, 400), dtype), ((1, 7), np.nan))
        self._check(_called("resample", time=0.02), patch)
        infinite = _with(patch, ((2, 7), np.inf))
        for period in (0.013, 0.02):
            got = RUST.resample(infinite, time=period)["data"]
            expected = np.asarray(infinite.resample(time=period).data)
            assert not np.isfinite(expected[1:3]).any()
            assert np.isnan(got[1:3]).all()
            assert np.isfinite(got[[0, 3]]).all()

    @pytest.mark.parametrize("unit", ["s", "ms", "us"])
    def test_coarse_times(self, unit):
        """Times in a coarser unit are resampled to nanoseconds, where
        dascore cuts each label to the unit (docs/deviations.md).
        """
        labels = (np.arange(40) * 100).astype(f"datetime64[{unit}]")
        patch = _patch((3, 40)).update_coords(time=labels)
        step = Fraction(int(np.timedelta64(100, unit) / np.timedelta64(1, "ns")))
        for count in (3, 13, 77):
            self._truly({"time": count, "samples": True}, patch, step=step)
        for tenths in (3, 17, 20):
            period = step * tenths / 10
            self._truly({"time": float(period / 10**9)}, patch, period, step)
        TestInterpolate._timed(None, patch)
        times = labels[:5] + np.timedelta64(37, unit)
        TestInterpolate._timed(times.astype("datetime64[ns]"), patch)

    def test_single_labels(self):
        """float32 labels, whose period numpy counts in float32."""
        labels = np.arange(5, dtype="float32") * np.float32(0.1)
        patch = _patch((3, 5)).update_coords(time=labels)
        for to in (0.2, 0.13, 0.04):
            self._check(_called("resample", time=to), patch)
        self._check(_called("resample", time=3, samples=True), patch)

    def test_coordinates(self):
        """What rides the dimension is left out, and whole numbers become
        floats. A period against the labels asks for samples below none.
        """
        self._check(_called("resample", time=0.02), _riding(_patch()))
        for held, sign in ((_time(400), 1), (_time(400, -10_000_000), -1)):
            patch = _patch().update_coords(time=held)
            for to in (0.013, 0.02, 1 / 450):
                with pytest.raises(ValueError, match="invalid number of data points"):
                    RUST.resample(patch, time=-sign * to)
        patch = _patch((60, 5), dims=("shot", "distance"))
        for to in (2, 3, 1.7, 0.4):
            self._check(_called("resample", shot=to), patch)

    @pytest.mark.parametrize("to", [0.02, 0.013, 1 / 450])
    def test_falling_labels(self, to):
        """Give the samples of the rising ones, last first; dascore gives
        none where it interpolates (docs/deviations.md).
        """
        falling = _patch().update_coords(time=_time(400, -10_000_000))
        got = RUST.resample(falling, time=-to)
        rising = RUST.resample(_patch(), time=to)
        # each label is cut down to its nanosecond, noise to 1000 between two
        np.testing.assert_allclose(got["data"], rising["data"], rtol=0, atol=1e-3)
        times, start = (x["coords"]["time"]["values"] for x in (got, rising))
        back = (start - start[0]).astype("int64")
        np.testing.assert_allclose((times[0] - times).astype("int64"), back, atol=1)
        numbers = _patch((6, 3)).update_coords(distance=np.arange(6)[::-1])
        assert RUST.resample(numbers, distance=-1.3)["data"].shape == (4, 3)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"tim": 1},
            {"time": 0},
            {"time": -0.02},
            {"time": 1e9},
            {"time": 1e10},
            {"time": np.inf},
            {"time": np.nan},
            {"shot": 0},
            {"time": 10 * q("m")},
            {"shot": 2 * q("m")},
            {"time": 0, "samples": True},
            {"time": -3, "samples": True},
        ],
    )
    def test_refusals(self, kwargs):
        """Each refusal has dascore's class and message."""
        patch = _patch((4, 30, 200), dims=("shot", "distance", "time"))
        self._check(_called("resample", **kwargs), patch)

    def test_uneven_labels(self):
        """Labels on no grid, and on several, are refused naming the fix."""
        patch = _patch()
        call = _called("resample", time=0.02)
        self._check(call, _uneven(patch))
        times = np.array(patch.get_array("time"))
        times[200:] += np.timedelta64(1, "s")
        self._check(call, patch.update_coords(time=times))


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
    "missing": _holed(NOISE),
    "float32 missing": _holed(_patch((7, 97), "float32")),
    "infinite": _with(NOISE, ((0, 5), np.inf), ((1, 7), -np.inf)),
    "flat": _with(NOISE, (0, 0), (np.s_[1, 10:60], 0)),
    "riders": _riding(NOISE),
    "distance riders": _riding(NOISE, "distance"),
    "uneven": _uneven(NOISE),
    "falling": _labelled(time=_time(17, -10_000_000)),
    "thirds": _labelled(time=_third(17)),
    "whole": _labelled(time=np.arange(17) * 3 - 5),
    "tenths": _labelled(time=dasrust.get_coord(start=0.0, step=0.1, shape=(17,))),
    "float32 tenths": _labelled(time=np.arange(17, dtype="float32") * np.float32(0.1)),
    "coarse": _labelled(time=np.arange(17).astype("datetime64[h]")),
    "feet": NOISE.set_units(distance="ft", time="s"),
    "scaled": NOISE.update_attrs(data_units="10 m/s"),
    "celsius": NOISE.update_attrs(data_units="°C"),
    "no units": NOISE.update_attrs(data_units=None),
    "another dimension": _labelled(offset=np.arange(17.0)),
    **{
        str(shape): _patch(shape, dims=("shot", "distance", "time")[-len(shape) :])
        for shape in (
            *((40,), (1,), (1, 97), (3, 1), (3, 2), (3, 3)),
            *((0, 97), (3, 0), (3, 4, 18), (2, 1, 97)),
        )
    },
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
    "magnitudes of windows": NOISE.stft(time=12, samples=True).abs(),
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


def _turned(patch, made):
    """Whether dascore turns the sign of what it made of a patch: the spectrum
    along an odd number of falling dimensions, or its inverse.
    """
    turned = False
    for name in {*patch.dims} ^ {*made.dims}:
        if name.startswith("ft_"):
            samples = made if name in patch.dims else patch
            labels = samples.get_array(name.removeprefix("ft_"))
            turned ^= len(labels) > 1 and labels[-1] < labels[0]
    return turned


def _negated(same):
    """The comparison with the answer dascore gives turned."""
    return lambda got, expected: same(got, -expected)


def _transform_met(held, coords):
    """What a transform holds is dascore's but for what docs/deviations.md
    gives: frequencies and lags about zero hold it, what rode a padded
    dimension has no blanks after it, the edges of its cells among them, and
    the taper of the windows is the same on both halves.
    """
    for name in set(held) - set(coords):
        assert re.fullmatch(r"_(.+)_associated_\1_(start|stop)", name)
        del held[name]
    for name, coord in coords.items():
        got, values = held[name], coord.values
        # an id says nothing of the float its labels are made in
        if (got["data_id"], repr(got["step"])) == (coord.data_id, repr(coord.step)):
            continue
        if name.startswith(("ft_", "lag_")):
            assert (got["values"] == 0).sum() == 1
            apart = (1e-6 if type(coord.step) is np.float32 else 1e-9) * abs(coord.step)
            np.testing.assert_allclose(got["values"], values, rtol=0, atol=apart)
        elif "_associated_" in name and len(got["values"]) < len(values):
            numbers = got["values"].astype(values.dtype)
            np.testing.assert_array_equal(numbers, values[: len(numbers)])
        elif name.startswith("_tile_analysis_"):
            np.testing.assert_allclose(got["values"], values, atol=1e-15)
        else:
            continue
        got |= {"values": values, "data_id": coord.data_id, "step": coord.step}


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


def _calls(name, same, *calls, over=False, **options):
    """Calls of one method, by what they say, with every mix of options; of
    the magnitudes of the samples where they are divided by (`over`).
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
            yield f"{name}({shown})", (_of_magnitudes(call) if over else call, same)


BOTH = ("time", "distance")
CALLS = dict(
    (
        *_calls("hilbert", _same_transform, *BOTH, "tim"),
        *_calls("envelope", _same_transform, *BOTH, "tim"),
        *_calls(
            *("dft", _same_transform, *BOTH, BOTH, BOTH[::-1], None, "offset"),
            *("time_start", ("time", "time_start")),
            real=(None, True, "time"),
            pad=(True, False),
        ),
        *_calls("idft", _same_transform, [], "time", "ft_time", BOTH, "offset"),
        *_calls(
            *("stalta", _same_ratio),
            *({"time": x} for x in ((0.05, 0.5), (0.013, 0.1), (0.5, 0.1), (0, 0.1))),
            *({"time": (50 * q("ms"), 0.5 * q("s"))}, {"time": (0.1, 10.0)}),
            *({"time": (1 * q("percent"), 10 * q("percent"))}, {"tim": (1, 2)}),
            *({"time": (0.1 * q("s"), 1)}, {"time": (0.1, 1 * q("s"))}),
            {"time": (10 * q("percent"), 0.5)},
            *({"distance": (2.0, 6)}, {"distance": (1 * q("ft"), 4 * q("m"))}),
            over=True,
        ),
        *_calls(
            *("stalta", _same_ratio),
            *({"time": x} for x in ((2, 11), (1, 3), (0, 3), (1, 401), (2.0, 3.0))),
            {"distance": (1, 4)},
            over=True,
            samples=(True,),
        ),
        *_calls(
            *("stft", _same_transform, {"time": 8}, {"time": 5}, {"distance": 3}),
            *({"time": 0.04 * q("s")}, {"time": 1}, {"time": 0}, {"time": 500}),
            *({"time": 8.0}, {"tim": 8}),
            samples=(True,),
            overlap=(50 * q("percent"), None, 3, 0),
        ),
        *_calls(
            *("stft", _same_transform, {"time": 0.08}, {"time": 10 * q("percent")}),
            *({"distance": 6}, {"distance": 10 * q("ft")}),
            nfft=(None, 16, 0.2 * q("s"), 2, 16.0),
        ),
        *_calls(
            *("stft", _same_transform, {"time": 8}),
            samples=(True,),
            overlap=(0.02 * q("s"), 90 * q("percent"), 101 * q("percent"), -1, 8, 2.0),
            taper_window=("hann", "boxcar"),
        ),
        *_calls("istft", _same_transform, []),
        *_calls(
            *("correlate", _same_transform, {"distance": 1}, {"time": 3}, {"shot": 0}),
            *({"time": np.array([2, 0])}, {"time": -1}, {"distance": 500}, {"tim": 1}),
            *({"distance": np.array([], "int64")}, {"distance": 1.0}),
            {"distance": 3 * q("ft")},
            samples=(True,),
            normalize=(False, True),
        ),
        *_calls(
            *("correlate", _same_transform, {"distance": 2.0}, {"distance": 2}),
            *({"distance": np.array([2.0, 4.0])}, {"distance": 2 * q("m")}),
            *({"distance": None}, {"distance": 5 * q("ft")}, {"distance": 2 * q("s")}),
            *({"time": _time(5).values[1::2]}, {"time": 0.01}, {"offset": 3.0}),
            *({dim: 30 * q("percent")} for dim in ("time", "distance")),
            lag_dim=(None, "time", "distance"),
        ),
    )
)


# what the Rust API leaves to dascore, in its words (docs/deviations.md)
LEFT = "|".join(
    (
        r"Data of complex\d+ are not processed",
        "dascore is needed",
        "The patch already has a dimension",
    )
)
COMPLEX = [name for name, held in PATCHES.items() if held.dtype.kind == "c"]
WINDOWS = [
    name
    for name, held in PATCHES.items()
    if any(f"ft_{dim}" in held.dims for dim in held.dims)
]
LEAVES = {
    *itertools.product(("stalta", "stft", "correlate"), COMPLEX),
    *itertools.product(("stalta", "dft", "stft", "correlate"), ["celsius"]),
    *itertools.product(["correlate"], ["magnitudes", "amplitudes"]),
    *itertools.product(("dft", "idft", "stft"), WINDOWS),
    ("istft", "tiles"),
}
# refused for what they are, not for what dascore makes of them first
# (docs/deviations.md)
REWORDED = ("cut", "detrended windows")
# correlated by the Rust API, which transforms no coordinates on the way
# where dascore fails on them (docs/deviations.md)
GIVES = {
    *itertools.product(["correlate"], WINDOWS),
    *itertools.product(["correlate"], ["taken", "falling", "(1, 97)", "(2, 1, 97)"]),
}


TRANSFORMS = ("dft", "idft", "stft", "istft", "correlate")
# where the Rust API reckons with the fractions of a nanosecond
EXACT = {(name, "thirds") for name in ("dft", "stft", "correlate")}


class TestAsDascore:
    """Every call gives on every patch what it gives in Python: its data,
    coordinates, attrs, history and ids, or its refusal, word for word.
    """

    @pytest.mark.parametrize("patch", PATCHES)
    @pytest.mark.parametrize("call", CALLS)
    def test_alike(self, call, patch):
        """One call on one patch."""
        name, (call, same) = call.split("(")[0], CALLS[call]
        if (name, patch) in EXACT:
            pytest.skip("compared in test_spectra_of_no_whole_nanosecond")
        rust, python = _both(call, PATCHES[patch])
        if (name, patch) in LEAVES and re.search(LEFT, str(rust.error)):
            return
        if (name, patch) in GIVES and python.error and not rust.error:
            return
        if patch == "taken" and name == "correlate" and python.error:
            # refused for its sources, as without the coordinates dascore fails on
            python = run(call, None, NOISE)
        if name in TRANSFORMS and not python.error and not rust.error:
            _transform_met(rust.value["coords"], python.value.coords.coord_map)
            if name != "correlate" and _turned(PATCHES[patch], python.value):
                same = _negated(same)
        _assert_same(rust, python, same)
        if patch not in REWORDED:
            _refused_alike(rust, python)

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
        """Which dascore cuts to whole nanoseconds and the Rust API does not
        (docs/deviations.md).
        """
        patch, _ = self._sampled(rate)
        data = np.asarray(patch.data)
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
                    with pytest.raises(CoordDataError, match="other frequencies"):
                        RUST.istft(other)

    @pytest.mark.parametrize("real", [None, True])
    @pytest.mark.parametrize("step", [10_000_000, -10_000_000])
    def test_a_spectrum_is_the_sum(self, step, real):
        """Of the samples times the waves at their times, whichever way the
        labels run, and inverted to the samples (docs/deviations.md).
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

    @pytest.mark.parametrize("step", [10_000_000, -10_000_000])
    def test_windows_are_sums(self, step):
        """Each spectrum that of its window's samples, tapered, about its
        middle, whichever way the labels run (docs/deviations.md).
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
        words = "Invert distance before it, or with it"
        with pytest.raises(dasrust.exceptions.ParameterError, match=words):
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
        one-sided spectrum (docs/deviations.md).
        """
        data = np.asarray(patch.data)
        back = RUST.idft(_taken_up(RUST.dft(patch, dim)), dim)["data"]
        assert back.dtype == "complex128"
        _same_transform(back, data.astype("complex128"))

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
        assert done.stdout.count("do not fit in memory") == 2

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

    def test_lags_along_falling_times(self):
        """Dascore refuses them; they are those along rising ones."""
        falling = PATCHES["falling"]
        call = _called("correlate", distance=1, samples=True)
        rust, _ = _both(call, falling)
        lags = falling.sort_coords("time").correlate(distance=1, samples=True)
        _same_transform(rust.value["data"][:, ::-1], lags.data)
        times = rust.value["coords"]["lag_time"]["values"]
        np.testing.assert_array_equal(times[::-1], lags.get_array("lag_time"))

    def test_every_source_by_position(self):
        """Every trace is a source however sources are given, where dascore
        reads the labels as positions (docs/deviations.md).
        """
        got = RUST.correlate(NOISE, distance=None, samples=True)
        expected = RUST.correlate(NOISE, distance=None)
        np.testing.assert_array_equal(got["data"], expected["data"])
        labels = got["coords"]["source_distance"]["values"]
        np.testing.assert_array_equal(labels, NOISE.get_array("distance"))

    def test_a_source_past_an_index(self):
        """Refused as numpy's cast of it to an index is, whatever that
        gives.
        """
        rust, python = _both(_called("correlate", distance=1e300, samples=True), NOISE)
        assert type(rust.error) is type(python.error)
        assert "out of bounds" in str(rust.error)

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

    def test_infinite_sources(self):
        """No lag of a trace with a source that is not finite is."""
        patch = _patch((2, 2)).new(data=np.array([[np.inf, 0.0], [1.0, 1.0]]))
        rust, python = _both(_called("correlate", distance=0.0), patch)
        assert np.isnan(python.value.data).all()
        _assert_same(rust, python)

    def test_magnitudes_of_odd_windows(self):
        """Real spectra are inverted as complex ones, where dascore drops the
        imaginary part of their phases (docs/deviations.md).
        """
        magnitudes = NOISE.stft(time=5, samples=True, nfft=9).abs()
        got = RUST.istft(magnitudes)["data"]
        held = magnitudes.new(data=magnitudes.data.astype("complex128"))
        _same_transform(got, held.istft().data)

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
