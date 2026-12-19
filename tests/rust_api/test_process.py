"""
The Rust API's processing methods against dasrust's Python patch, which the
boundary suite keeps equal to dascore's, through `_engine._rust_api`: the
data, the coordinates, the history and ids, and what each refuses.

Kernels both run are compared exactly. The Rust API designs its filters
itself, in its own order of operations, so its sections differ from scipy's
in the last bits, and a filtered sample by `_close`'s bounds.
"""

import numpy as np
import pytest
from dascore.units import get_quantity as q
from scipy.signal import iirfilter, iirnotch, sos2tf, sosfilt_zi

import dasrust
from dasrust import _engine
from rust_api.test_patch import _assert_same, _both

RUST = _engine._rust_api
FLOATS = ("float64", "float32")
INTS = ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64")


def _close(bound):
    """Compare data to within `bound` of the largest input sample, 1000, and
    float32 data to within 2e-7 of it more: one rounding of it to float32.
    """

    def same(got, expected):
        rounding = 2e-4 if expected.dtype == np.float32 else 0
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


def _check(call, patch, bound=1e-12):
    """The Rust API gives what the Python patch gives, refusals by their
    class and message.
    """
    rust, python = _both(call, patch)
    _assert_same(rust, python, _close(bound))
    if python.error is not None:
        assert type(rust.error) is type(python.error)
        assert str(rust.error) == str(python.error)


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
