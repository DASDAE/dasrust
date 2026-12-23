"""
The kernels area reviews' findings (`.scratch/review-astra-2/kernels-*.md`,
R3b), each a case that failed before its fix.
"""

import warnings

import dascore
import numpy as np
import pyarrow as pa
import pytest

import dasrust
from test_kernels import computed
from test_spectral_analyses import numpys


def _both(call, make):
    """`call` of the patch `make` builds, dascore's and dasrust's backend's."""
    out = []
    for dc in (dascore, dasrust):
        patch = make(dc)
        if dc is dasrust:
            patch = patch.set_backend("dasrust")
        out.append(np.asarray(call(patch).data))
    return out


def test_an_empty_outer_axis_of_stalta():
    """An empty slice keeping its strides gives an empty result (kernels-a B1)."""
    base = np.ones((1, 8, 2))
    base.flags.writeable = False

    def make(dc):
        coords = {"a": np.arange(0.0), "time": np.arange(8.0), "b": np.arange(2.0)}
        return dc.Patch(data=base[:0], coords=coords, dims=("a", "time", "b"))

    theirs, ours = _both(lambda p: p.stalta(time=(2, 4), samples=True), make)
    assert theirs.shape == ours.shape == (0, 8, 2)


def test_a_lane_of_tiny_samples_is_the_engines():
    """Samples below 1e-30 in float32 lose accuracy, not the engine
    (docs/deviations.md): a trace of them beside an ordinary one.
    """
    data = np.random.default_rng(1).standard_normal((2, 500)).astype("f4")
    data[1] *= np.float32(1e-33)
    coords = {"distance": np.arange(2.0), "time": np.arange(500.0)}

    def make(dc):
        return dc.Patch(data=data, coords=coords, dims=("distance", "time"))

    call = lambda p: p.detrend("time")  # noqa: E731
    expected = np.asarray(call(make(dascore)).data)
    got, ran = computed(call, make(dasrust))
    assert ran
    assert np.abs(got - expected)[1].max() < 1e-6 * np.abs(expected[1]).max()


def test_a_zero_peak_amplitude_keeps_numpys_sign():
    """Signed zeros tie as numpy's reduction ties them (kernels-a B3)."""

    def make(dc):
        coords = {"distance": [0.0], "ft_time": [0.0, 1.0]}
        return dc.Patch(
            data=np.array([[0.0, -0.0]]), coords=coords, dims=("distance", "ft_time")
        )

    call = lambda p: p.spectral_peak_amplitude(spectral_format="power")  # noqa: E731
    theirs, ours = _both(call, make)
    assert np.signbit(theirs).tolist() == np.signbit(ours).tolist() == [True]


@pytest.mark.parametrize("dtype", ["M8[ns]", "m8[ns]"])
def test_nat_exports_as_null(dtype):
    """NaT is Arrow's null (kernels-b B2)."""
    values = np.array([0, -(2**63)], dtype="i8").view(dtype)
    theirs, ours = pa.array(values), pa.array(dasrust.Array(values))
    assert ours.null_count == theirs.null_count == 1
    assert ours.equals(theirs)


@pytest.mark.parametrize(("amplitude", "step"), [(1e200, 1e150)])
def test_a_slope_filter_past_its_steps_float(amplitude, step):
    """A float64 spectrum times the step past the floats is numpy's (kernels-b B4)."""
    data = np.zeros((4, 8))
    data[:, 2] = amplitude
    call = lambda p: p.slope_filter(filt=[1, 2, 3, 4], invert=True)  # noqa: E731
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with np.errstate(all="ignore"):
            numpys(call, data, step=step)


def test_a_kurtosis_variance_underflowing_is_dascores():
    """A variance whose square underflows is numba's ZeroDivisionError
    (kernels-b B5).
    """

    def make(dc):
        return dc.Patch(
            data=np.arange(5.0) * 1e-100,
            coords={"time": np.arange(5.0)},
            dims=("time",),
        )

    for dc in (dascore, dasrust):
        patch = make(dc)
        if dc is dasrust:
            patch = patch.set_backend("dasrust")
        with pytest.raises(ZeroDivisionError):
            np.asarray(patch.kurtosis(time=3, samples=True, recursive=False).data)
