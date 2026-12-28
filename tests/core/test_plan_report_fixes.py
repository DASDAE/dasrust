"""
The planning and index area reviews' findings
(`.scratch/review-astra-2/{plan-a,plan-b,index-catalog}.md`, R3a), each a
case that failed before its fix.
"""

from fractions import Fraction

import numpy as np
import pytest
from dascore.exceptions import InvalidSpoolQueryError, ParameterError
from dascore.units import get_quantity, m

from boundary import both

M = np.iinfo("i8").max
T = "datetime64[ns]"


def _patch(dc, coord, name="x"):
    n = len(coord)
    return dc.Patch(data=np.arange(n), coords={name: coord}, dims=(name,))


class TestDescendingPhase:
    """A descending fractional grid's first phase is worked out in i128,
    where its i64 product would wrap.
    """

    def test_an_emptied_row(self):
        """A row a selection narrows keeps the sample at its phase."""

        def chunked(dc):
            step = Fraction(-5_000_000_000_000_000_001, 1_000_000_000_000)
            coord = dc.get_coord(start=np.datetime64(0, "ns"), step=step, shape=(3,))
            spool = dc.spool([_patch(dc, coord)])
            low = np.datetime64(-6_000_000_000_000_000, "ns")
            zero = np.datetime64(0, "ns")
            return spool.select(x=(low, None)).select(x=(zero, zero)).chunk(x=None)

        both(chunked)

    def test_a_lattice(self):
        """A chunk keeps the first label."""

        def chunked(dc):
            step = Fraction(-(4 * 10**18 + 1), 10**18)
            coord = dc.get_coord(start=100, step=step, shape=(8,))
            return dc.spool([_patch(dc, coord)]).chunk(x=8, keep_partial=True)

        both(chunked)

    def test_a_selected_envelope(self):
        """A selection states the envelope of the samples it keeps."""

        def selected(dc):
            step = Fraction(-(2**62 + 1), 3_000_000_000)
            coord = dc.get_coord(start=np.datetime64(0, "ns"), step=step, shape=(4,))
            ends = (-4 * 10**18, -2 * 10**18)
            window = tuple(np.datetime64(x, "ns") for x in ends)
            return dc.spool([_patch(dc, coord, "time")]).select(time=window)

        both(selected)


class TestBooleans:
    """A coordinate of booleans has no envelope columns."""

    @pytest.mark.parametrize("name", ["x", "flag"])
    @pytest.mark.parametrize("verb", ["get_gaps", "get_coverage"])
    def test_reports_refuse_it(self, name, verb):
        """As a dimension or along one, it can't be reported on."""

        def run(dc):
            flags = np.array([True, False])
            along = {"x": {"x": flags}, "flag": {"d": [1, 2], "flag": ("d", flags)}}
            coords = along[name]
            patch = dc.Patch(np.arange(2), coords, (next(iter(coords)),))
            return getattr(dc.spool(patch), verb)(name)

        assert isinstance(both(run).error, ParameterError)

    @pytest.mark.parametrize("name", ["time", "distance"])
    @pytest.mark.parametrize("verb", ["get_gaps", "get_coverage"])
    def test_reports_of_a_name_with_columns(self, name, verb):
        """Time and distance have columns in any case, and no rows to report."""

        def run(dc):
            coords = {"x": np.arange(4), name: ("x", np.arange(4) % 2 == 0)}
            spool = dc.spool(dc.Patch(np.arange(4), coords, ("x",)))
            return getattr(spool, verb)(name)

        assert len(both(run).value) == 0

    def test_no_group_of_its_ends(self):
        """Nor does it group a chunk."""

        def run(dc):
            coords = {"x": [1, 2], "flag": ("x", np.array([True, False]))}
            spool = dc.spool(dc.Patch(np.arange(2), coords, ("x",)))
            return spool.chunk(x=None, group=("flag_min",))

        assert isinstance(both(run).error, InvalidSpoolQueryError)


class TestReports:
    """plan-a.md, B2 and B4."""

    def test_an_empty_text_groups_with_none(self):
        """An empty text and none are one group."""

        def gaps(dc):
            labelled = dc.Patch(
                data=np.zeros(2),
                coords={"time": np.array([0, 1]), "label": ("time", ["", ""])},
                dims=("time",),
            )
            bare = dc.Patch(data=np.zeros(2), coords={"time": [5, 6]}, dims=("time",))
            return dc.spool([labelled, bare]).get_gaps("time", group="label_min")

        both(gaps)

    @pytest.mark.parametrize("name", ["get_gaps", "get_coverage"])
    @pytest.mark.parametrize("window", [(0, 1), (3, 3), (1.2, 1.8)])
    def test_attrs_of_emptied_patches_group(self, name, window):
        """The patches that a selection left empty tell which attrs there are."""

        def report(dc):
            depth = ("x", np.array([0.0, 1.0, 4.0, 9.0]))
            patches = [
                dc.Patch(
                    data=np.zeros(4),
                    coords={"x": np.arange(4.0) + 4 * k, "depth": depth},
                    dims=("x",),
                    attrs={"tag": tag},
                )
                for k, tag in enumerate("ab")
            ]
            spool = dc.spool(patches).select(x=(0, 2)).select(depth=window)
            return getattr(spool, name)("x", group="tag")

        both(report)

    @pytest.mark.parametrize(
        ("name", "dtype"),
        [("get_gaps", T), ("get_gaps", "timedelta64[ns]"), ("get_coverage", T)],
    )
    def test_a_gap_past_an_i64(self, name, dtype):
        """A gap numpy cannot subtract raises its OverflowError."""

        def report(dc):
            starts = (-8 * 10**18, 8 * 10**18)
            patches = [_patch(dc, np.array([s, s + 1], dtype=dtype)) for s in starts]
            return getattr(dc.spool(patches), name)("x")

        both(report)


def test_an_inferred_step_of_promoted_labels():
    """Members' labels join in the dtype numpy promotes them to (plan-a B3)."""

    def plan(dc):
        labels = [np.array([0.0, 1.0, 3.0], "f4"), np.array([4.123456789, 7.2, 9.3])]
        coords = [dc.get_coord(data=x, units="m") for x in labels]
        patches = [_patch(dc, c) for c in coords]
        return dc.spool(patches).chunk_plan(x=3.0, keep_partial=True, tolerance=10 * m)

    both(lambda dc: plan(dc).outputs["x_step"].tolist())


class TestRiders:
    """plan-b.md, B2 and B3: riders a concatenation joins."""

    @staticmethod
    def _joined(dc, labels, dtypes):
        parts = [
            dc.Patch(
                data=np.arange(2),
                dims=("x",),
                coords={
                    "x": np.arange(2 * i, 2 * i + 2),
                    "clock": ("x", np.array(x, dtype=d)),
                },
            )
            for i, (x, d) in enumerate(zip(labels, dtypes))
        ]
        return dc.spool(parts).concatenate(x=None)

    def test_instants_and_durations_state_no_envelope(self):
        """Riders of two families state no envelope or step."""
        labels, dtypes = ([0, 1], [2, 3]), (T, "timedelta64[ns]")
        both(lambda dc: self._joined(dc, labels, dtypes).get_contents())

    @pytest.mark.parametrize("dtype", ["timedelta64[ns]", T])
    def test_a_step_past_an_i64(self, dtype):
        """Ends a step past an i64 apart refuse the concatenation, as
        pandas' addition refuses them in dascore's plan.
        """
        labels = ([M - 4, M - 1], [-M, -M + 3])
        both(lambda dc: self._joined(dc, labels, (dtype, dtype)))


def test_a_datetime_count_past_an_i64():
    """A datetime arange counts in C's int64, as numpy's does (plan-b B4)."""

    def chunked(dc):
        labels = np.array([0, 10**18, 4 * 10**18], dtype=T)
        coord = dc.get_coord(data=labels, snap=False)
        spool = dc.spool([_patch(dc, coord, "time")])
        window = np.timedelta64(3 * 10**18, "ns")
        return spool.chunk(time=window, keep_partial=True).get_contents()

    both(chunked)


def test_a_nan_percent_is_open():
    """A NaN percentage of a time is an open bound (index-catalog B1)."""

    def selected(dc):
        t = np.datetime64("2020-01-01") + np.arange(4) * np.timedelta64(1, "s")
        nan = np.nan * get_quantity("percent")
        spool = dc.spool([_patch(dc, t, "time")]).select(
            time=(nan, None), relative=True
        )
        return spool, spool.select(time=(t[0], t[0]))

    both(selected)
