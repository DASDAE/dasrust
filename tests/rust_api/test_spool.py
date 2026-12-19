"""
The Rust API's memory spool (`crates/dasrust`) against `dasrust.spool`,
which the boundary suite keeps equal to dascore's, through
`_engine._rust_api`: the relation a spool of patches reads, column by
column beside the bindings' own.
"""

import numpy as np
import pytest

import dasrust
from core.spool_cases import build_patch, spool_case
from dasrust import _engine

RUST = _engine._rust_api
START = np.datetime64("2024-01-02T00:00:00", "ns")
NSLC = ("source_id", "network", "station", "location", "seed_channel")


def _case_patches(seed):
    """The patches of a seeded spool case, as dasrust builds them."""
    return [build_patch(dasrust, spec) for spec in spool_case(seed)["patches"]]


def _trace(rng, k):
    """A one-channel `(channel, time)` patch with MiniSEED's text
    coordinates along `channel`, its codes as attrs too.
    """
    codes = {
        "network": rng.choice(["IU", "UW", "XX"]),
        "station": f"S{int(rng.integers(0, 40)):03d}",
        "location": rng.choice(["", "00", "10"]),
        "seed_channel": rng.choice(["BHZ", "HHZ", "EHN"]),
    }
    net, sta, loc, cha = codes.values()
    source = f"FDSN:{net}_{sta}_{loc}_{cha[0]}_{cha[1]}_{cha[2]}"
    start = START + np.timedelta64(int(rng.integers(0, 600)), "s")
    coords = {
        "channel": np.arange(1),
        "time": dasrust.get_coord(
            start=start,
            step=np.timedelta64(10, "ms"),
            shape=(int(rng.integers(5, 50)),),
        ),
    }
    for name, label in zip(NSLC, [source, *codes.values()], strict=True):
        coords[name] = ("channel", np.array([label]))
    data = rng.random((1, coords["time"].shape[0])).astype(np.float32)
    attrs = {
        "station": codes["station"],
        "network": codes["network"],
        "tag": f"t{k % 3}",
    }
    return dasrust.Patch(
        data=data, coords=coords, dims=("channel", "time"), attrs=attrs
    )


def _traces(seed, count=12):
    """One-channel patches as a MiniSEED reader's, seeded."""
    rng = np.random.default_rng(seed)
    return [_trace(rng, k) for k in range(count)]


def _assorted():
    """Patches whose attrs hold every kind the index types, and values it
    holds none of.
    """
    base = dasrust.get_example_patch()
    return [
        base.update_attrs(
            gain=2.5, flag=True, count=3, shot=START, span=np.timedelta64(5, "s")
        ),
        base.update_attrs(
            gain=np.nan, flag=False, tag="", shot=np.datetime64("NaT", "ns")
        ),
        base.update_attrs(code="x", history=("a",), data_units="m/s"),
        base.update_attrs(code=7),
    ]


class TestRelation:
    """The relation the Rust API builds equals the bindings' of the same patches."""

    def _assert_same(self, patches):
        python, rust = RUST.relation(patches)
        assert list(rust) == list(python)
        for name, column in python.items():
            assert rust[name] == column, name

    @pytest.mark.parametrize("case", range(60))
    def test_spool_cases(self, case):
        """The seeded cases' patches: times of every family, runs, riders."""
        self._assert_same(_case_patches(case))

    @pytest.mark.parametrize("case", range(5))
    def test_traces(self, case):
        """One-channel patches with text coordinates and code attrs."""
        self._assert_same(_traces(case))

    def test_attrs_of_every_kind(self):
        """Numbers, flags, times, durations, text; nulls, NaN, NaT and lists out."""
        self._assert_same(_assorted())
