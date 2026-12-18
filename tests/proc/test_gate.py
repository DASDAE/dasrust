"""
The processing gate: dascore's processing on dasrust patches gives what it
gives on dascore's own, for each gate function in its common forms.
"""

import re

import dascore
import numpy as np
import pytest
from dascore.units import Hz, percent

from boundary import both
from guards.test_mvp import MVP
from proc.signal_cases import build_signal, rate, signal_case, span

SEEDS = range(8)


def _every(p, n):
    """Every n-th time label."""
    return p.get_array("time")[::n]


def _other(p):
    """A dimension other than time, or time itself."""
    return next((d for d in p.dims if d != "time"), "time")


def _rolled(p, method, **kwargs):
    return getattr(p.rolling(**kwargs), method)()


FORMS = {
    "pass_filter": {
        "low": lambda p: p.pass_filter(time=(None, rate(p, "time") / 5)),
        "high": lambda p: p.pass_filter(time=(rate(p, "time") / 10, None)),
        "band": lambda p: p.pass_filter(
            time=(rate(p, "time") / 20, rate(p, "time") / 4)
        ),
        "hz": lambda p: p.pass_filter(time=(None, rate(p, "time") / 5 * Hz)),
        "causal": lambda p: p.pass_filter(
            corners=2, zerophase=False, time=(None, rate(p, "time") / 5)
        ),
        "distance": lambda p: p.pass_filter(
            **{_other(p): (None, rate(p, _other(p)) / 4)}
        ),
    },
    "decimate": {
        "iir": lambda p: p.decimate(time=2),
        "fir": lambda p: p.decimate(time=2, filter_type="fir"),
        "none": lambda p: p.decimate(time=3, filter_type=None),
        "distance": lambda p: p.decimate(**{_other(p): 2}, filter_type=None),
    },
    "resample": {
        "coarser": lambda p: p.resample(time=span(p, "time") * 2),
        "uneven": lambda p: p.resample(time=span(p, "time") * 1.5),
        "hz": lambda p: p.resample(time=rate(p, "time") / 2 * Hz),
        "distance": lambda p: p.resample(**{_other(p): span(p, _other(p)) * 2}),
    },
    "interpolate": {
        "subset": lambda p: p.interpolate(time=_every(p, 3)),
        "cubic": lambda p: p.interpolate(time=_every(p, 2)[1:-1], kind="cubic"),
        "nearest": lambda p: p.interpolate(time=_every(p, 2), kind="nearest"),
    },
    "detrend": {
        "linear": lambda p: p.detrend("time"),
        "constant": lambda p: p.detrend("time", type="constant"),
        "other": lambda p: p.detrend(_other(p)),
    },
    "demean": {
        "time": lambda p: p.demean("time"),
        "other": lambda p: p.demean(_other(p)),
    },
    "taper": {
        "ends": lambda p: p.taper(time=0.05),
        "start": lambda p: p.taper(time=(0.1, None), window_type="triang"),
        "both": lambda p: p.taper(time=(0.2, 0.12)),
        "percent": lambda p: p.taper(time=10 * percent),
        "other": lambda p: p.taper(**{_other(p): 0.1}),
    },
    "normalize": {
        "l2": lambda p: p.normalize("time"),
        "l1": lambda p: p.normalize("time", norm="l1"),
        "max": lambda p: p.normalize("time", norm="max"),
        "bit": lambda p: p.normalize(_other(p), norm="bit"),
    },
    "standardize": {
        "time": lambda p: p.standardize("time"),
        "other": lambda p: p.standardize(_other(p)),
    },
    "dft": {
        "time": lambda p: p.dft("time"),
        "real": lambda p: p.dft("time", real=True),
        "two": lambda p: p.dft(p.dims),
        "unpadded": lambda p: p.dft("time", pad=False),
        "psd": lambda p: p.dft("time", real=True, output="PSD"),
        "db": lambda p: p.dft("time", real=True, output="AS", db=True),
    },
    "idft": {
        "time": lambda p: p.dft("time").idft(),
        "real": lambda p: p.dft("time", real=True).idft(),
        "two": lambda p: p.dft(p.dims).idft(),
    },
    "hilbert": {"time": lambda p: p.hilbert("time")},
    "envelope": {
        "time": lambda p: p.envelope("time"),
        "other": lambda p: p.envelope(_other(p)),
    },
    "differentiate": {
        "time": lambda p: p.differentiate("time"),
        "order": lambda p: p.differentiate(_other(p), order=4),
        "step": lambda p: p.differentiate("time", step=2),
    },
    "integrate": {
        "time": lambda p: p.integrate("time"),
        "definite": lambda p: p.integrate("time", definite=True),
        "other": lambda p: p.integrate(_other(p), definite=True),
    },
    **{
        name: {
            "time": lambda p, n=name: getattr(p, n)("time"),
            "all": lambda p, n=name: getattr(p, n)(None),
            "squeeze": lambda p, n=name: getattr(p, n)(_other(p), dim_reduce="squeeze"),
            "reduced": lambda p, n=name: getattr(p, n)("time", dim_reduce="mean"),
            "dims": lambda p, n=name: getattr(p, n)(p.dims),
        }
        for name in ("mean", "sum", "max", "min", "std")
    },
    "rolling": {
        "mean": lambda p: _rolled(p, "mean", time=span(p, "time") * 4),
        "step": lambda p: _rolled(
            p, "max", time=span(p, "time") * 4, step=span(p, "time") * 2
        ),
        "center": lambda p: _rolled(p, "sum", time=span(p, "time") * 5, center=True),
        "samples": lambda p: _rolled(p, "median", samples=True, **{_other(p): 2}),
    },
    "roll": {
        "samples": lambda p: p.roll(time=5, samples=True),
        "value": lambda p: p.roll(time=span(p, "time") * 3),
        "coords": lambda p: p.roll(update_coord=True, samples=True, **{_other(p): 1}),
    },
    "pad": {
        "samples": lambda p: p.pad(time=10, samples=True),
        "sides": lambda p: p.pad(time=(2, 3), samples=True, constant_values=1.0),
        "value": lambda p: p.pad(time=span(p, "time") * 4),
        "unexpanded": lambda p: p.pad(
            expand_coords=False, samples=True, **{_other(p): 2}
        ),
    },
    "fillna": {
        "zero": lambda p: p.fillna(0),
        "finite": lambda p: p.fillna(1.5, include_inf=False),
    },
    "dropna": {
        "time": lambda p: p.dropna("time"),
        "all": lambda p: p.dropna(_other(p), how="all"),
    },
    "where": {
        "patch": lambda p: p.where(p > 0),
        "array": lambda p: p.where(np.asarray(p.data) > 0, other=0),
        "other": lambda p: p.where(p > 0, other=p * 2),
    },
}
CASES = [
    pytest.param(name, form, call, id=f"{name}-{form}")
    for name, forms in FORMS.items()
    for form, call in forms.items()
]


class TestGate:
    """Each gate function, in each of its forms, on generated patches."""

    @pytest.mark.parametrize("number", SEEDS)
    @pytest.mark.parametrize(("name", "form", "call"), CASES)
    def test_form(self, name, form, call, number):
        """One form of one gate function on one generated patch."""
        case = signal_case(number)
        both(lambda dc: call(build_signal(dc, case)))

    @pytest.mark.parametrize(("name", "form", "call"), CASES)
    def test_example(self, name, form, call):
        """One form of one gate function on the example patch."""
        both(lambda dc: call(dc.get_example_patch()))

    def test_seeds_cover(self):
        """The generated patches include a time of two runs and three dims."""
        patches = [build_signal(dascore, signal_case(s)) for s in SEEDS]
        assert any(p.get_coord("time").runs_count == 2 for p in patches)
        assert any(p.ndim == 3 for p in patches)

    def test_all_listed(self):
        """Every gate function in the MVP list has forms here."""
        start = MVP.index("**Processing from dascore: the gate subset.**")
        section = MVP[start : MVP.index("The other processing methods", start)]
        listed = set(re.findall(r"`(\w+)`", section.split("\n", 1)[1]))
        assert listed == set(FORMS)
