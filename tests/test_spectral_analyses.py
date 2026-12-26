"""
The engine's K8 spectral kernels: `whiten`, `correlate`, `slope_filter`.
Each is dascore's within a bound (`docs/deviations.md`): rustfft and scipy's
pocketfft round their transforms differently, and the bound carries that
rounding through each operation as its conditioning says.
"""

import warnings

import dascore
import numpy as np
import pytest
import scipy.fft as sft
from dascore.proc.filter import PassFilter
from dascore.proc.rolling import _rolling_mean
from dascore.proc.whiten import Whiten
from dascore.transform.fbe import Fbe
from dascore.transform.fourier import _dft_kernel
from dascore.transform.stalta import Stalta
from scipy.ndimage import uniform_filter1d
from scipy.signal import hilbert

import dasrust
from test_kernels import VIEWS, computed


def record(dc, dtype, rows=6, length=1001, step=0.004):
    """Tones and noise along time, distance by time."""
    rng = np.random.default_rng(rows + length)
    t = np.arange(length) * step
    tones = sum(np.sin(2 * np.pi * f * t + f) for f in (7.0, 31.0, 90.0))
    data = tones + rng.standard_normal((rows, length)) * 0.3
    coords = {"distance": np.arange(rows) * 2.0, "time": t}
    patch = dc.Patch(data=data.astype(dtype), coords=coords, dims=("distance", "time"))
    return patch.set_units(time="s", distance="m")


def eps(dtype):
    """The float's epsilon."""
    return float(np.finfo(np.dtype(dtype)).eps)


WHITEN = {
    "unit": {},
    "smooth": {"smooth_size": 5.0},
    "water": {"smooth_size": 5.0, "water_level": 0.05},
    "taper": {"smooth_size": 3.0, "time": (5, 10, 80, 100)},
    "water_taper": {"smooth_size": 3.0, "water_level": 0.2, "time": (5, 10, 80, 100)},
}


def whitening_bound(patch, kwargs):
    """The bound on each lane of `whiten`: each bin's FFT error (4 epsilons
    times log2 of the padded length times the lane's root sum of squares, in
    the spectrum's scale) divided by its smoothed amplitude, times one and
    the bin's whitened magnitude; the bins' own rounding and the inverse's;
    summed over the bins as the inverse sums them. One value a lane,
    broadcast along the axis.
    """
    meta = patch.drop_data()
    _, plan = Whiten(**kwargs).get_metadata(meta)
    axis, data = plan["axis"], np.asarray(patch.data)
    z = _dft_kernel(data, np, sft, cast=False, **plan["dft"])
    a = np.abs(z).astype(np.float64)
    m = plan["idft"]["sizes"][0]
    e = eps(data.dtype)
    if plan["window"] is None:
        w = a
    else:
        w = uniform_filter1d(np.abs(z), plan["window"], axis=axis, mode="wrap")
        if kwargs.get("water_level") is not None:
            peak = w.max(axis=axis, keepdims=True)
            w = np.maximum(w, kwargs["water_level"] * peak)
        w = w.astype(np.float64)
    g = 1.0 if plan["env"] is None else np.asarray(plan["env"], dtype=np.float64)
    # the spectrum's root sum of squares over the root of its length (Parseval)
    rms = np.sqrt((a**2).sum(axis=axis, keepdims=True) * 2 / m)
    fft = 4 * e * np.log2(m) * rms
    per_bin = g * (fft * (1 + a / w) / w + (8 + 4 * np.log2(m)) * e * a / w)
    # the inverse divides by the step, as the whitening keeps no scale
    return 2 / m * per_bin.sum(axis=axis, keepdims=True) / float(plan["idft"]["step"])


def raised(call, theirs, ours):
    """Whether dascore refused `call`; if so, dasrust refused it alike."""
    try:
        call(theirs)
    except Exception as error:
        with pytest.raises(type(error)):
            computed(call, ours)
        return True
    return False


def within(got, expected, bound):
    """`got` is `expected`'s dtype and shape, within `bound`; the largest
    share of the bound used.
    """
    assert got.dtype == expected.dtype and got.shape == expected.shape
    assert np.array_equal(np.isnan(got), np.isnan(expected))
    gap = np.abs(got.astype(np.float64) - expected)
    used = np.where(np.isnan(expected), 0.0, gap) / bound
    assert np.all(used <= 1), used.max()
    return used.max()


class TestWhiten:
    """Whitening is dascore's within the conditioned FFT bound."""

    @pytest.mark.parametrize("view", VIEWS)
    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    @pytest.mark.parametrize("name", WHITEN)
    def test_within_bound(self, name, dtype, view):
        """The values, dtype and shape dascore gives, run by the engine."""
        shape, kwargs = VIEWS[view], WHITEN[name]
        theirs, ours = shape(record(dascore, dtype)), shape(record(dasrust, dtype))
        call = lambda p: p.whiten(**kwargs)  # noqa: E731
        if raised(call, theirs, ours):
            return
        expected = np.asarray(call(theirs).data)
        got, ran = computed(call, ours)
        assert ran
        within(got, expected, whitening_bound(theirs, kwargs))

    def test_along_distance(self):
        """Whitened along the axis not innermost in memory."""
        kwargs = {"distance": None, "smooth_size": 0.02}
        theirs, ours = record(dascore, "float64", 64), record(dasrust, "float64", 64)
        call = lambda p: p.whiten(**kwargs)  # noqa: E731
        got, ran = computed(call, ours)
        assert ran
        within(got, call(theirs).data, whitening_bound(theirs, kwargs))

    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    def test_a_water_level_for_each_trace(self, dtype):
        """A trace much weaker than the one beside it is held to a part of its
        own largest amplitude, and one of zeros stays zeros.
        """
        kwargs = {"smooth_size": 5.0, "water_level": 0.05}
        scale = np.array([[1.0], [1e-3], [0.0]], dtype)
        both = (record(dc, dtype, 3) for dc in (dascore, dasrust))
        theirs, ours = (p.new(data=np.asarray(p.data) * scale) for p in both)
        call = lambda p: p.whiten(**kwargs)  # noqa: E731
        expected = np.asarray(call(theirs).data)
        got, ran = computed(call, ours)
        assert ran
        assert not got[2].any() and not expected[2].any()
        heard = theirs.select(distance=(0, 2), samples=True)
        within(got[:2], expected[:2], whitening_bound(heard, kwargs))

    def test_nan_is_numpys(self):
        """Data holding NaN run dascore's kernel."""
        data = record(dascore, "float64").data.copy()
        data[2, 40] = np.nan
        call = lambda p: p.whiten(smooth_size=5.0)  # noqa: E731
        expected = call(record(dascore, "float64").new(data=data)).data
        got, ran = computed(call, record(dasrust, "float64").new(data=data))
        assert not ran
        np.testing.assert_array_equal(got, expected)

    def test_zeros_are_numpys(self):
        """A smoothing of zero (silent data) is numpy's, which divides by it."""
        data = np.zeros((4, 200))
        call = lambda p: p.whiten(smooth_size=5.0)  # noqa: E731
        theirs = record(dascore, "float64", 4, 200).new(data=data)
        with pytest.warns(RuntimeWarning):
            expected = call(theirs).data
        with pytest.warns(RuntimeWarning):
            got, ran = computed(call, record(dasrust, "float64", 4, 200).new(data=data))
        assert not ran
        np.testing.assert_array_equal(got, expected)

    def test_spectrum_is_numpys(self):
        """A patch transformed already whitens its spectrum through numpy."""
        spectrum = record(dasrust, "float64").dft("time", real=True)
        call = lambda p: p.whiten(smooth_size=5.0)  # noqa: E731
        expected = call(spectrum).data
        got, ran = computed(call, spectrum)
        assert not ran
        np.testing.assert_array_equal(got, expected)


CORRELATE = {
    "one": lambda p: p.correlate(distance=0, samples=True),
    "two": lambda p: p.correlate(distance=[0, 3], samples=True),
    "normalized": lambda p: p.correlate(distance=[1, 4], samples=True, normalize=True),
    "time_sources": lambda p: p.correlate(time=[0, 10], samples=True),
}


class TestCorrelate:
    """Correlation with sources among the traces is dascore's within the
    FFT bound times the energies.
    """

    @pytest.mark.parametrize("view", VIEWS)
    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    @pytest.mark.parametrize("name", CORRELATE)
    def test_within_bound(self, name, dtype, view):
        """The values, dtype and shape dascore gives, run by the engine."""
        shape, call = VIEWS[view], CORRELATE[name]
        theirs, ours = shape(record(dascore, dtype)), shape(record(dasrust, dtype))
        if raised(call, theirs, ours):
            return
        expected = call(theirs)
        got, ran = computed(call, ours)
        assert ran
        lag = next(d for d in expected.dims if d.startswith("lag_"))
        axis = theirs.dims.index(lag.removeprefix("lag_"))
        m = expected.shape[expected.dims.index(lag)]
        data = np.asarray(theirs.data).astype(np.float64)
        energy = (data**2).sum(axis=axis)
        if name == "normalized":
            energy = np.ones_like(energy)
        sources = {"one": [0], "two": [0, 3], "normalized": [1, 4]}.get(name, [0, 10])
        # (trace, source) energies, as the lags lie: the lag axis broadcast
        pair = np.sqrt(energy[:, None] * energy[None, sources])
        pair = np.expand_dims(pair, expected.dims.index(lag))
        bound = 4 * eps(dtype) * np.log2(m) * pair
        within(got, np.asarray(expected.data), bound)

    def test_nan_is_numpys(self):
        """Data holding NaN run dascore's kernel."""
        data = record(dascore, "float64").data.copy()
        data[2, 40] = np.nan
        call = CORRELATE["one"]
        expected = call(record(dascore, "float64").new(data=data)).data
        got, ran = computed(call, record(dasrust, "float64").new(data=data))
        assert not ran
        np.testing.assert_array_equal(got, expected)

    def test_other_is_numpys(self):
        """A correlation with another patch's traces is numpy's."""

        def call(patch):
            other = patch.select(time=(0, 50), samples=True)
            return patch.correlate(other=other, lag_dim="time")

        expected = call(record(dascore, "float64")).data
        got, ran = computed(call, record(dasrust, "float64"))
        assert not ran
        np.testing.assert_array_equal(got, expected)


SLOPES = {
    "pass": lambda p: p.slope_filter(filt=[100, 200, 800, 1000]),
    "directional": lambda p: p.slope_filter(
        filt=[-800, -400, 400, 800], directional=True
    ),
    "notch": lambda p: p.slope_filter(filt=[100, 200, 800, 1000], invert=True),
}


class TestSlopeFilter:
    """The slope filter is dascore's within the FFT bound of the input."""

    @pytest.mark.parametrize("view", VIEWS)
    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    @pytest.mark.parametrize("name", SLOPES)
    def test_within_bound(self, name, dtype, view):
        """The values, dtype and shape dascore gives, run by the engine:
        within 4 epsilons times log2 of the padded size times the input's
        largest magnitude.
        """
        shape, call = VIEWS[view], SLOPES[name]
        theirs = shape(record(dascore, dtype, 40))
        ours = shape(record(dasrust, dtype, 40))
        if raised(call, theirs, ours):
            return
        expected = np.asarray(call(theirs).data)
        got, ran = computed(call, ours)
        assert ran
        size = np.prod([2 * n for n in theirs.shape])  # past dascore's padded size
        bound = 4 * eps(dtype) * np.log2(size) * np.abs(theirs.data).max()
        within(got, expected, bound)

    def test_nan_is_numpys(self):
        """Data holding NaN run dascore's kernel."""
        data = record(dascore, "float64", 40).data.copy()
        data[2, 40] = np.nan
        call = SLOPES["pass"]
        expected = call(record(dascore, "float64", 40).new(data=data)).data
        got, ran = computed(call, record(dasrust, "float64", 40).new(data=data))
        assert not ran
        np.testing.assert_array_equal(got, expected)


SPECTRA = {
    "fft": lambda p: p.dft("time", real=True),
    "psd": lambda p: p.dft("time", real=True, output="PSD"),
    "amplitude": lambda p: p.dft("time", real=True, output="AS"),
    "two_sided": lambda p: p.dft("time"),
}

EXACT_DESCRIPTORS = {
    "centroid": lambda p: p.spectral_centroid(),
    "centroid_band": lambda p: p.spectral_centroid(fmin=10, fmax=100),
    "median": lambda p: p.median_frequency(),
    "peak_frequency": lambda p: p.spectral_peak_frequency(),
    "peak_amplitude": lambda p: p.spectral_peak_amplitude(fmin=20),
}

BOUNDED_DESCRIPTORS = {
    "entropy": lambda p: p.spectral_entropy(),
    "entropy_normalized": lambda p: p.spectral_entropy(normalize=True),
    "kurtosis": lambda p: p.spectral_kurtosis(),
    "flatness": lambda p: p.spectral_flatness(),
}


def spectrum(dc, dtype, form):
    """A record's spectrum along time, made by scipy (dc's numpy backend)."""
    return SPECTRA[form](record(dc, dtype))


class TestDescriptors:
    """The descriptors of spectra: four bit for bit, three within a bound."""

    @pytest.mark.parametrize("view", ["whole", "transposed", "selected"])
    @pytest.mark.parametrize("form", ["fft", "psd", "amplitude"])
    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    @pytest.mark.parametrize("name", EXACT_DESCRIPTORS)
    def test_exact(self, name, dtype, form, view):
        """The values, dtype and shape dascore gives, run by the engine."""
        call = EXACT_DESCRIPTORS[name]
        theirs, ours = spectrum(dascore, dtype, form), spectrum(dasrust, dtype, form)
        theirs, ours = _viewed(theirs, view), _viewed(ours, view)
        expected = np.asarray(call(theirs).data)
        got, ran = computed(call, ours)
        # numpy's vector loops are quicker on complex64 coefficients, and
        # at the peak frequency on complex128
        quicker = dtype == "float64" and name != "peak_frequency"
        assert ran == (form != "fft" or quicker)
        assert got.dtype == expected.dtype and got.shape == expected.shape
        np.testing.assert_array_equal(got, expected)

    @pytest.mark.parametrize("form", ["fft", "psd"])
    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    @pytest.mark.parametrize("name", BOUNDED_DESCRIPTORS)
    def test_bounded(self, name, dtype, form):
        """Within 64 epsilons of the power's float times the result's
        magnitude (at least one): logarithms, exponentials and powers numpy's
        vector loops round their own way.
        """
        call = BOUNDED_DESCRIPTORS[name]
        theirs, ours = spectrum(dascore, dtype, form), spectrum(dasrust, dtype, form)
        expected = np.asarray(call(theirs).data)
        got, ran = computed(call, ours)
        assert ran == (form != "fft" or dtype == "float64" or name == "kurtosis")
        power = np.float32 if dtype == "float32" and form == "fft" else np.float64
        bound = 64 * eps(power) * np.maximum(np.abs(expected), 1)
        within(got, expected, bound)

    def test_two_sided_is_numpys(self):
        """A two-sided spectrum's symmetry check (and refusal) is dascore's."""
        call = EXACT_DESCRIPTORS["centroid"]
        theirs = spectrum(dascore, "float64", "two_sided")
        ours = spectrum(dasrust, "float64", "two_sided")
        expected = np.asarray(call(theirs).data)
        got, ran = computed(call, ours)
        assert not ran
        np.testing.assert_array_equal(got, expected)

    def test_dropped_negatives(self):
        """Negative frequencies dropped: the kept bins, bit for bit."""
        call = lambda p: p.spectral_centroid(negative_frequencies="drop")  # noqa: E731
        theirs = spectrum(dascore, "float64", "two_sided")
        ours = spectrum(dasrust, "float64", "two_sided")
        expected = np.asarray(call(theirs).data)
        got, ran = computed(call, ours)
        assert ran
        np.testing.assert_array_equal(got, expected)


def _viewed(patch, view):
    """A spectrum whole, transposed, or a selection of its rows."""
    if view == "transposed":
        return patch.transpose(*reversed(patch.dims))
    if view == "selected":
        return patch.select(distance=(1, -1), samples=True)
    return patch


FBE = {
    "db": {"window": 0.02, "time": (10, 50)},
    "linear": {"window": 0.02, "db": False, "time": (10, 50)},
    "stepped": {"window": 0.02, "step": 0.008, "time": (10, 50)},
}


class TestFbe:
    """A band's energy is dascore's within the window means' bound (§5)
    carried through the root and the logarithm; the filter is exact.
    """

    @pytest.mark.parametrize("view", VIEWS)
    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    @pytest.mark.parametrize("name", FBE)
    def test_within_bound(self, name, dtype, view):
        """The values, dtype and shape dascore gives, NaN where dascore's are."""
        shape, kwargs = VIEWS[view], FBE[name]
        theirs, ours = shape(record(dascore, dtype)), shape(record(dasrust, dtype))
        call = lambda p: p.fbe(**kwargs)  # noqa: E731
        if raised(call, theirs, ours):
            return
        expected = np.asarray(call(theirs).data)
        got, ran = computed(call, ours)
        assert ran
        _, plan = Fbe(**kwargs).get_metadata(theirs.drop_data())
        filtered = PassFilter().numpy_kernel(
            np.asarray(theirs.data), axis=plan["axis"], sos=plan["sos"]
        )
        roll = {k: plan[k] for k in ("window", "step", "axis", "pandas")}
        mean = _rolling_mean(filtered**2, **roll)
        b = (np.log2(plan["window"]) + 3) * eps(dtype) * (filtered**2).max()
        energy = np.sqrt(mean)
        de = np.minimum(b / energy, np.sqrt(b))
        if kwargs.get("db", True):
            near = 8 * eps("float64") * np.abs(expected)
            bound = 20 / np.log(10) * de / energy + near
        else:
            bound = de + 8 * eps("float64") * energy
        bound = np.where(np.isnan(expected), 1.0, bound)
        assert np.array_equal(np.isnan(got), np.isnan(expected))
        within(got, expected, bound)


PWS = {
    "default": {"stack_dim": "distance"},
    "squeezed": {"stack_dim": "distance", "dim_reduce": "squeeze"},
    "power": {"stack_dim": "distance", "power": 1.5},
}


class TestPhaseWeightedStack:
    """The stack is dascore's within the FFT bound over each sample's
    magnitude, as the phasors carry it.
    """

    @pytest.mark.parametrize("view", VIEWS)
    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    @pytest.mark.parametrize("name", PWS)
    def test_within_bound(self, name, dtype, view):
        """The values, dtype and shape dascore gives."""
        shape, kwargs = VIEWS[view], PWS[name]
        theirs, ours = shape(record(dascore, dtype)), shape(record(dasrust, dtype))
        call = lambda p: p.phase_weighted_stack(**kwargs)  # noqa: E731
        if raised(call, theirs, ours):
            return
        expected = np.asarray(call(theirs).data)
        got, ran = computed(call, ours)
        assert ran
        data = np.asarray(theirs.data)
        t_axis, s_axis = theirs.dims.index("time"), theirs.dims.index("distance")
        a = hilbert(data, axis=t_axis)
        e = eps(dtype)
        amp = np.maximum(np.abs(a), e)
        n, m = data.shape[t_axis], data.shape[s_axis]
        da = 4 * e * np.log2(n) * np.abs(a).max(axis=t_axis, keepdims=True)
        dmean = (2 * da / amp).mean(axis=s_axis, keepdims=True) + 4 * e
        coherence = np.abs((a / amp).mean(axis=s_axis, keepdims=True))
        p = kwargs.get("power", 2.0)
        weight = coherence**p
        dw = p * np.maximum(coherence, dmean) ** (p - 1) * dmean + 4 * e * weight
        mean_x = data.mean(axis=s_axis, keepdims=True)
        rounded = weight * (np.log2(m) + 2) * e * np.abs(data).max()
        bound = np.abs(mean_x) * dw + rounded
        bound = bound + 4 * e * np.abs(mean_x * weight)
        if kwargs.get("dim_reduce") == "squeeze":
            bound = bound.squeeze(axis=s_axis)
        within(got, expected, bound)


STALTA = {
    "short": lambda p: p.stalta(time=(0.02, 0.1)),
    "samples": lambda p: p.stalta(time=(3, 40), samples=True),
}


class TestStalta:
    """The ratio of rolling means is dascore's within the window means'
    bound (§5) carried through the quotient.
    """

    @pytest.mark.parametrize("view", VIEWS)
    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    @pytest.mark.parametrize("name", STALTA)
    @pytest.mark.parametrize("energy", [False, True])
    @pytest.mark.parametrize("rows", [6, 1])
    def test_within_bound(self, name, dtype, view, energy, rows):
        """Each ratio within (b_s + |r| b_l) / |lta|, b_w the bound on a
        window's mean: log2 of its length plus three epsilons of the data's
        float times the data's largest magnitude.
        """
        shape, call = VIEWS[view], STALTA[name]
        # one trace rolls through pandas
        make = lambda dc: shape(record(dc, dtype, rows))  # noqa: E731
        theirs, ours = make(dascore), make(dasrust)
        if energy:  # an envelope's square, as detection runs it
            squared = (p.new(data=np.asarray(p.data) ** 2) for p in (theirs, ours))
            theirs, ours = squared
        if raised(call, theirs, ours):
            return
        expected = np.asarray(call(theirs).data)
        got, ran = computed(call, ours)
        assert ran
        kwargs = {"time": (0.02, 0.1)}
        if name == "samples":
            kwargs = {"time": (3, 40), "samples": True}
        _, plan = Stalta(**kwargs).get_metadata(theirs.drop_data())
        data = np.asarray(theirs.data)
        roll = dict(step=1, axis=plan["axis"], pandas=plan["pandas"])
        lta = _rolling_mean(data, window=plan["sizes"][1], **roll)
        e, top = eps(dtype), np.abs(data).max()
        b_s, b_l = ((np.log2(w) + 3) * e * top for w in plan["sizes"])
        bound = (b_s + np.abs(expected) * b_l) / np.abs(lta)
        bound = np.where(np.isnan(expected), 1.0, bound)
        within(got, expected, bound)
        assert np.array_equal(np.isnan(got), np.isnan(expected))


KURTOSIS = {
    "recursive": lambda p: p.kurtosis(time=0.05),
    "recursive_distance": lambda p: p.kurtosis(distance=4.0),
    "windowed": lambda p: p.kurtosis(time=0.05, recursive=False),
    "windowed_even": lambda p: p.kurtosis(time=8, samples=True, recursive=False),
}


class TestKurtosis:
    """The kurtosis is dascore's numba loop's, bit for bit, laid out alike."""

    @pytest.mark.parametrize("view", VIEWS)
    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    @pytest.mark.parametrize("name", KURTOSIS)
    def test_matches(self, name, dtype, view):
        """The values, dtype, shape and strides dascore gives."""
        shape, call = VIEWS[view], KURTOSIS[name]
        theirs, ours = shape(record(dascore, dtype)), shape(record(dasrust, dtype))
        if raised(call, theirs, ours):
            return
        expected = np.asarray(call(theirs).data)
        got, ran = computed(call, ours)
        assert ran
        assert got.dtype == expected.dtype and got.shape == expected.shape
        np.testing.assert_array_equal(got, expected)
        assert got.strides == expected.strides

    def test_constant_is_nan(self):
        """A constant channel has no variance: NaN, as numba's loop gives."""
        data = record(dascore, "float64").data.copy()
        data[1] = 3.0
        call = KURTOSIS["recursive"]
        expected = call(record(dascore, "float64").new(data=data)).data
        got, ran = computed(call, record(dasrust, "float64").new(data=data))
        assert ran
        np.testing.assert_array_equal(got, expected)


def plain(dc, data, dims=("distance", "time"), step=0.004):
    """A patch of `data`, distance by time unless told."""
    coords = {
        dims[0]: np.arange(data.shape[0]) * (2.0 if dims[0] == "distance" else step),
        dims[1]: np.arange(data.shape[1]) * (step if dims[1] == "time" else 2.0),
    }
    return dc.Patch(data=data, coords=coords, dims=dims)


def numpys(call, data, **kwargs):
    """`call` of `data` is numpy's on the dasrust backend: the engine
    declines it, and the values and warnings are dascore's.
    """
    with warnings.catch_warnings(record=True) as theirs:
        warnings.simplefilter("always")
        expected = np.asarray(call(plain(dascore, data, **kwargs)).data)
    with warnings.catch_warnings(record=True) as ours:
        warnings.simplefilter("always")
        got, ran = computed(call, plain(dasrust, data, **kwargs))
    assert not ran
    assert [type(w.message) for w in ours] == [type(w.message) for w in theirs]
    assert got.dtype == expected.dtype
    np.testing.assert_array_equal(got, expected)


class TestReview:
    """The counterpart review's cases (K8), each failing before its fix."""

    def test_long_stack_sums_in_numpys_order(self):
        """A stack along a long contiguous axis sums as numpy's pairwise."""
        data = np.full((4, 100_000), 1.0001, dtype="f4")
        call = lambda p: p.phase_weighted_stack("distance")  # noqa: E731
        dims = ("time", "distance")
        expected = np.asarray(call(plain(dascore, data, dims=dims)).data)
        got, ran = computed(call, plain(dasrust, data, dims=dims))
        assert ran
        np.testing.assert_allclose(got, expected, rtol=8 * eps("float32"))

    def test_normalized_energy_sums_in_numpys_order(self):
        """A normalized correlation's energy is summed as numpy sums it."""
        data = np.zeros((2, 10_000))
        data[:, 5000] = 0.1
        call = lambda p: p.correlate(distance=0, samples=True, normalize=True)  # noqa: E731
        expected = np.asarray(call(plain(dascore, data)).data)
        got, ran = computed(call, plain(dasrust, data))
        assert ran
        m = expected.shape[1]
        within(got, expected, 4 * eps("float64") * np.log2(m) + 0 * expected)

    def test_correlation_past_the_float_is_numpys(self):
        """Products the step would have kept finite overflow: numpy's."""
        data = np.zeros((2, 64), dtype="f4")
        data[:, 32] = 1e19
        numpys(lambda p: p.correlate(distance=[0, 1], samples=True), data)

    def test_stalta_near_zero_is_numpys(self):
        """A long-term mean within its bound of zero is numpy's to divide by."""
        row = np.array([1, 1e-8, -1, 1, 1e-8, -1], dtype="f4")
        call = lambda p: p.stalta(time=(1, 3), samples=True)  # noqa: E731
        numpys(call, np.tile(row, (2, 1)))

    def test_entropy_past_the_float_is_numpys(self):
        """Powers past the float are numpy's, which warns of them."""
        call = lambda p: p.spectral_entropy(spectral_format="amplitude")  # noqa: E731

        def spectrum(dc):
            coords = {"distance": [0.0], "ft_time": [0.0, 1.0]}
            data = np.array([[1e200, 1.0]])
            return dc.Patch(data=data, coords=coords, dims=("distance", "ft_time"))

        with warnings.catch_warnings(record=True) as theirs:
            warnings.simplefilter("always")
            expected = np.asarray(call(spectrum(dascore)).data)
        with warnings.catch_warnings(record=True) as ours:
            warnings.simplefilter("always")
            got, ran = computed(call, spectrum(dasrust))
        assert not ran and len(ours) == len(theirs) > 0
        np.testing.assert_array_equal(got, expected)

    def test_float32_slope_overflow_is_numpys(self):
        """A float32 transform that overflows in dascore is numpy's."""
        call = lambda p: p.slope_filter(filt=[100, 200, 800, 1000])  # noqa: E731
        numpys(call, np.full((8, 64), 1e37, dtype="f4"))

    @pytest.mark.parametrize("power", [np.float64(1.5), np.int64(2)])
    def test_numpy_scalar_powers_are_numpys(self, power):
        """A numpy scalar's power promotes float32 data, as numpy's does."""
        call = lambda p: p.phase_weighted_stack("distance", power=power)  # noqa: E731
        data = np.random.default_rng(3).standard_normal((6, 200)).astype("f4")
        numpys(call, data)

    def test_unsmoothed_zero_bins_are_numpys(self):
        """Unsmoothed, a zero bin's phase is its signed parts' angle, which
        the FFT's rounding decides: numpy's.
        """
        numpys(lambda p: p.whiten(), -np.zeros((2, 4)))
