"""
Short-time transforms in the engine (realfft): `stft` of real data along
the last axis, and `istft` of its spectra. dascore plans each (windows,
taper, FFT length, phases, dual window); the engine cuts, transforms and
blends each lane. rustfft orders its butterflies otherwise than scipy's
and numpy's pocketfft, so the results are within a stated bound, not bit
for bit; everything else (the windows' zeros, the tapers' products, the
order the windows are added in) is dascore's.
"""

import dascore
import numpy as np
import pytest
from dascore.utils.signal import get_dual_taper

import dasrust
from test_kernels import computed
from test_steps import sampled

# Each bin within this many epsilons of the dtype, times log2 of the FFT's
# length, times its window's largest magnitude of dascore's result.
FFT_EPSILONS = 4

# name: (window samples, overlap, taper, nfft)
FORMS = {
    "half": (64, None, "hann", None),
    "abutting": (50, 0, "boxcar", None),
    "three_quarters": (40, 30, "hann", None),
    "padded": (60, 30, "hann", 128),
    "odd": (37, 20, ("tukey", 0.3), None),
}
VIEWS = {
    "whole": lambda p: p,
    "selected": lambda p: p.select(time=(3, -2), samples=True),
    "flipped": lambda p: p.flip("time"),
    "distances": lambda p: p.select(distance=(1, 5), samples=True),
}


def stft(name):
    """The stft of a form, overlap given unless it is dascore's default."""
    size, overlap, taper, nfft = FORMS[name]
    kwargs = {"time": size, "samples": True, "taper_window": taper, "nfft": nfft}
    if overlap is not None:
        kwargs["overlap"] = overlap
    return lambda p: p.stft(**kwargs)


def within_stft(got, expected, nfft):
    """Each window's bins within the bound of dascore's."""
    assert got.dtype == expected.dtype and got.shape == expected.shape
    eps = np.finfo(expected.real.dtype).eps
    # each window's bins: the windows last, the bins before them
    scale = np.abs(expected).max(axis=-2, keepdims=True)
    bound = FFT_EPSILONS * eps * np.log2(nfft) * scale
    assert np.all(np.abs(got - expected) <= bound)


def within_istft(got, expected, spectra, name):
    """Each sample within the bound of dascore's, from its lane's inverses."""
    size, overlap, taper, nfft = FORMS[name]
    nfft = nfft or size
    stride = size - (size // 2 if overlap is None else overlap)
    eps = np.finfo(expected.dtype).eps
    # the samples' step is 0.01 s (`sampled`)
    cycles = spectra.get_coord("ft_time").values * 0.01
    factor = 0.01 * np.exp(2j * np.pi * cycles * (size // 2))
    windows = np.moveaxis(spectra.data, -1, -2) / factor
    inverses = np.fft.irfft(windows.astype(np.complex128), n=nfft, axis=-1)
    largest = np.abs(inverses).max(axis=(-2, -1))[..., None]
    _, synthesis = get_dual_taper(taper, (size,), (stride,))
    cover = max(np.abs(synthesis[i::stride]).sum() for i in range(stride))
    bound = FFT_EPSILONS * eps * np.log2(nfft) * cover * largest
    assert got.dtype == expected.dtype and got.shape == expected.shape
    assert np.all(np.abs(got - expected) <= bound)


class TestStft:
    """The windows' spectra within the bound of dascore's, laid out alike."""

    @pytest.mark.parametrize("view", VIEWS)
    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    @pytest.mark.parametrize("name", FORMS)
    def test_matches(self, name, dtype, view):
        """The spectra, coordinates and layout dascore gives, the engine's FFTs."""
        shape = VIEWS[view]
        theirs = stft(name)(shape(sampled(dascore, 300, dtype)))
        out_patch = None

        def call(p):
            nonlocal out_patch
            out_patch = stft(name)(p)
            return out_patch

        got, ran = computed(call, shape(sampled(dasrust, 300, dtype)))
        assert ran
        within_stft(got, theirs.data, FORMS[name][3] or FORMS[name][0])
        assert got.strides == theirs.data.strides
        assert out_patch.dims == theirs.dims
        assert out_patch.coords.equals(theirs.coords)

    @pytest.mark.parametrize(
        "call",
        [
            lambda p: p.transpose("time", "distance").stft(time=64, samples=True),
            lambda p: p.stft(time=64, samples=True, detrend=True),
            lambda p: (p + 1j).stft(time=64, samples=True),
            lambda p: p.stft(time=8, distance=4, samples=True),
        ],
        ids=["transposed", "detrended", "complex", "two_axes"],
    )
    def test_numpys(self, call):
        """Along another axis, detrended, complex or of two axes: numpy's."""
        got, ran = computed(call, sampled(dasrust, 300, "float64"))
        assert not ran
        np.testing.assert_array_equal(got, call(sampled(dascore, 300, "float64")).data)

    def test_nan_is_numpys(self):
        """Data holding NaN are numpy's to transform."""
        patch = sampled(dascore, 300, "float64")
        data = patch.data.copy()
        data[2, 7] = np.nan
        ours = dasrust.Patch(data=data, coords=patch.coords, dims=patch.dims)
        got, ran = computed(stft("half"), ours)
        assert not ran
        expected = stft("half")(patch.new(data=data)).data
        np.testing.assert_array_equal(got, expected)

    def test_overflow_is_numpys(self):
        """Spectra past the float are numpy's to make."""
        patch = sampled(dascore, 300, "float32")
        data = patch.data.copy()
        data[1, 100:140] = 3e38
        ours = dasrust.Patch(data=data, coords=patch.coords, dims=patch.dims)
        with np.errstate(all="ignore"):
            got, ran = computed(stft("half"), ours)
            expected = stft("half")(patch.new(data=data)).data
        assert not ran
        np.testing.assert_array_equal(got, expected)

    def test_subnormal_is_numpys(self):
        """Spectra among the subnormal floats are numpy's to round."""
        patch = sampled(dascore, 300, "float32")
        data = np.full(patch.shape, np.float32(1e-40))
        ours = dasrust.Patch(data=data, coords=patch.coords, dims=patch.dims)
        got, ran = computed(stft("half"), ours)
        assert not ran
        np.testing.assert_array_equal(got, stft("half")(patch.new(data=data)).data)


class TestPool:
    """Lanes enough to split across the engine's pool, both ways."""

    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    def test_round_trip(self, dtype):
        """The spectra and the samples back, in bound, from many lanes."""
        theirs = sampled(dascore, 10_000, dtype)
        spectra, ran = computed(stft("padded"), sampled(dasrust, 10_000, dtype))
        assert ran and theirs.data.size > 65_536
        within_stft(spectra, stft("padded")(theirs).data, 128)
        made = stft("padded")(sampled(dasrust, 10_000, dtype))
        got, ran = computed(lambda p: p.istft(), made)
        assert ran
        expected = stft("padded")(theirs).istft()
        within_istft(got, expected.data, stft("padded")(theirs), "padded")


class TestIstft:
    """Each lane blended back within the bound of dascore's."""

    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    @pytest.mark.parametrize("name", [n for n in FORMS if n != "abutting"])
    def test_matches(self, name, dtype):
        """The samples dascore gives of its spectra, the engine's inverses."""
        theirs = stft(name)(sampled(dascore, 300, dtype))
        # numpy's stft on a patch made by hand: the spectra are dascore's
        spectra = stft(name)(sampled(dasrust, 300, dtype))
        expected = theirs.istft()
        got, ran = computed(lambda p: p.istft(), spectra)
        assert ran
        within_istft(got, expected.data, theirs, name)
        out = spectra.set_backend("dasrust").istft()
        assert out.dims == expected.dims and out.coords.equals(expected.coords)

    @pytest.mark.parametrize("step", [1e155, 1e-156])
    def test_extreme_steps(self, step):
        """A factor whose square leaves the floats inverts as numpy's does."""
        coords = {"time": np.arange(64) * step}
        data = np.linspace(0.1, 1, 64) / step
        made = dascore.Patch(data=data, coords=coords, dims=("time",))
        spectra = made.stft(time=8, samples=True, overlap=4, taper_window="boxcar")
        expected = spectra.istft().data
        got, ran = computed(lambda p: p.istft(), spectra)
        assert ran
        np.testing.assert_allclose(got, expected, rtol=1e-13, atol=0)

    def test_subnormal_is_numpys(self):
        """Inverses among the subnormal floats are numpy's to round."""
        patch = sampled(dascore, 300, "float64")
        data = np.full(patch.shape, 1e-310)
        spectra = stft("half")(patch.new(data=data))
        got, ran = computed(lambda p: p.istft(), spectra)
        assert not ran
        np.testing.assert_array_equal(got, spectra.istft().data)

    def test_interpolated_is_numpys(self):
        """An interpolated stack's starts are floats; dascore places them."""
        spectra = stft("half")(sampled(dascore, 300, "float64"))
        times = spectra.get_coord("time").values[::2]
        thinned = spectra.interpolate(time=times)
        got, ran = computed(lambda p: p.istft(), thinned)
        assert not ran
        np.testing.assert_array_equal(got, thinned.istft().data)

    def test_thinned_is_numpys(self):
        """A stack missing windows is placed a window at a time by dascore."""
        spectra = stft("half")(sampled(dasrust, 300, "float64"))
        thinned = spectra.select(time=(2, None), samples=True)
        got, ran = computed(lambda p: p.istft(), thinned)
        assert not ran
        theirs = stft("half")(sampled(dascore, 300, "float64"))
        expected = theirs.select(time=(2, None), samples=True).istft().data
        np.testing.assert_array_equal(got, expected)


class TestChained:
    """Chained on a file's unread patch: one run, dascore's values in bound."""

    @pytest.fixture(scope="class")
    def path(self, tmp_path_factory):
        """A DASDAE file of float64 samples."""
        path = tmp_path_factory.mktemp("stft") / "samples.h5"
        sampled(dasrust, 1001, "float64").io.write(path, "dasdae")
        return path

    @staticmethod
    def chained(call, path):
        """`call` chained on the file's unread patch, in one run of two
        steps, and as the engine computes it on values made, a step at a time.
        """
        before = dasrust._engine.kernel_counts()
        got = np.asarray(call(dasrust.spool(path)[0]).data)
        after = dasrust._engine.kernel_counts()
        assert after["runs"] - before["runs"] == 1
        assert after["computed"] - before["computed"] == 2
        eager = np.asarray(call(dasrust.spool(path)[0].load()).data)
        return got, eager

    def test_detrend_then_stft(self, path):
        """A detrend and the spectra in one run: the steps' own bits."""
        call = lambda p: stft("half")(p.detrend("time"))  # noqa: E731
        got, eager = self.chained(call, path)
        np.testing.assert_array_equal(got, eager)
        assert got.strides == eager.strides

    def test_stft_then_istft(self, path):
        """The spectra and the lanes back in one run: the steps' own bits,
        each step within its bound of dascore's (above).
        """
        call = lambda p: stft("three_quarters")(p).istft()  # noqa: E731
        got, eager = self.chained(call, path)
        np.testing.assert_array_equal(got, eager)
