"""The O1 counterpart review's accepted findings, kept as regressions."""

import pickle

import dascore
import numpy as np

import daso3
from boundary import both


def _along_x(dc, shape=(8,), dims=("x",)):
    """A patch of float labels along each of its dims."""
    coords = {d: np.arange(float(n)) for d, n in zip(dims, shape, strict=True)}
    return dc.Patch(
        data=np.arange(float(np.prod(shape))).reshape(shape), coords=coords, dims=dims
    )


class TestPickledHints:
    """An unpickled view keeps its selections without its log (1)."""

    def test_selected_plan_reads_its_selection(self):
        """A selected plan's rows load as selected after a round trip."""
        spool = daso3.spool([_along_x(daso3)]).chunk(x=None).select(x=(2, 4))
        back = pickle.loads(pickle.dumps(spool))
        assert back[0].get_array("x").tolist() == spool[0].get_array("x").tolist()

    def test_a_later_selection_reads(self):
        """A selection after the round trip loads, as before it."""
        spool = daso3.spool([_along_x(daso3, (6, 6), ("x", "y"))])
        spool = spool.chunk(x=None).select(x=(1, 4))
        back = pickle.loads(pickle.dumps(spool)).select(x=(2, 3), y=(1, 2))
        assert back[0].shape == spool.select(x=(2, 3), y=(1, 2))[0].shape


def _channels(dc):
    """Three patches of two channels along float time, end to end."""
    return [
        dc.Patch(
            data=np.ones((2, 6)) * k,
            coords={"distance": [0.0, 1.0], "time": (np.arange(6) + k * 6) * 0.1},
            dims=("distance", "time"),
        )
        for k in range(3)
    ]


class TestUnionRechunk:
    """A re-chunk of a selected memory union keeps the selection (2)."""

    def test_keeps_the_channel(self):
        """As the same patches in one memory spool do."""
        ps = _channels(daso3)
        union = (daso3.spool(ps[:1]) + daso3.spool(ps[1:])).select(distance=(0, 0))
        live = daso3.spool(ps).select(distance=(0, 0))
        shapes = [
            [p.shape for p in s.chunk(time=0.3).chunk(time=None)] for s in (union, live)
        ]
        assert shapes[0] == shapes[1]
        assert {s[0] for s in shapes[0]} == {1}


class TestPickledContents:
    """A spool equals its pickle, envelopes of several kinds included (3)."""

    def test_equal_after_a_round_trip(self):
        """The first of a number and a duration patch, presented alike."""
        p = _along_x(daso3, (3,))
        q = p.update_coords(x=np.arange(3) * np.timedelta64(1, "s"))
        spool = daso3.spool([p, q])[:1]
        back = pickle.loads(pickle.dumps(spool))
        assert spool.get_contents()["x_min"].dtype == back.get_contents()["x_min"].dtype
        assert spool == back


class TestConcatenateGroups:
    """concatenate groups by the envelopes the frame shows (4)."""

    def test_grouped_by_a_rider(self):
        """Riders of durations beside numbers show none, so they group."""

        def run(dc):
            patches = [
                dc.Patch(
                    data=np.zeros(2),
                    coords={"x": np.arange(2.0) + start, "distance": ("x", labels)},
                    dims=("x",),
                )
                for start, labels in [
                    (0, np.array([0.0, 1.0])),
                    (2, np.array([0, 1]) * np.timedelta64(1, "s")),
                    (4, np.array([2, 3]) * np.timedelta64(1, "s")),
                ]
            ]
            spool = dc.spool(patches).concatenate(x=None, group=["distance_min"])
            return [p.shape for p in spool]

        both(run)


class TestCoverageOverflow:
    """A coverage span past pandas' range raises as dascore's does (5)."""

    def test_raises(self):
        """Five centuries of nanoseconds overflow a span."""

        def run(dc):
            second = np.timedelta64(1, "s")
            patches = [
                dc.Patch(
                    data=np.zeros(2),
                    coords={"time": np.datetime64(t, "ns") + np.arange(2) * second},
                    dims=("time",),
                )
                for t in ("1700-01-01", "2200-01-01")
            ]
            return dc.spool(patches).get_coverage()

        both(run)


class TestCarriedDtypes:
    """A report carries a column in the dtype dascore's frames give it (6)."""

    def test_boolean_attr(self):
        """A flag both patches state is numpy's bool in both reports."""

        def dtypes(dc):
            patches = [
                dc.Patch(
                    data=np.zeros(3),
                    coords={"x": np.arange(3.0) + start},
                    dims=("x",),
                    attrs={"flag": True},
                )
                for start in (0, 5)
            ]
            spool = dc.spool(patches)
            reports = (
                spool.get_gaps("x", group=["flag"]),
                spool.get_coverage("x", group=["flag"]),
            )
            return [str(r["flag"].dtype) for r in reports]

        assert dtypes(daso3) == dtypes(dascore)
