"""Planning findings of the area reviews, kept as regressions."""

from fractions import Fraction

import dascore
import numpy as np
import pytest

from boundary import both

T0 = np.datetime64("2020-01-01", "ns")
# A step past float64's exact integers, in nanoseconds.
WIDE = np.timedelta64(2**53 + 1, "ns")


def _flagged(dc, flags):
    """One-dimensional patches one after another, each with its flag."""
    out = []
    for k, flag in enumerate(flags):
        time = dc.get_coord(data=np.arange(3) + 3 * k)
        attrs = {"flag": flag}
        out.append(
            dc.Patch(
                data=np.zeros(3), coords={"time": time}, dims=("time",), attrs=attrs
            )
        )
    return out


def _wide(dc, starts=(0,)):
    """Three-sample patches stepping WIDE, starting that many steps on."""
    out = []
    for k in starts:
        time = dc.get_coord(start=T0 + k * WIDE, step=WIDE, shape=(3,))
        out.append(dc.Patch(data=np.zeros(3), coords={"time": time}, dims=("time",)))
    return out


class TestBoolGroups:
    """A bool groups with its equal number, as pandas groups them."""

    @pytest.mark.parametrize("flags", [[True, 1.0], [False, 0.0, 0]])
    def test_chunk(self, flags):
        """The patches merge as one group."""
        both(
            lambda dc: list(
                dc.spool(_flagged(dc, flags)).chunk(time=None, group="flag")
            )
        )

    def test_coverage(self):
        """Coverage reports one group."""
        both(
            lambda dc: dc.spool(_flagged(dc, [True, 1.0])).get_coverage(
                "time", group="flag"
            )
        )


class TestTermsPastAnIndex:
    """Exact-grid terms an index integer cannot hold are refused."""

    def _patch(self, dc):
        coord = dc.get_coord(start=0, step=Fraction(2**63 + 1, 2**32), shape=(2,))
        return dc.Patch(data=np.array([10.0, 20.0]), coords={"x": coord}, dims=("x",))

    def test_contents(self):
        """A memory spool's contents refuse them."""
        both(lambda dc: dc.spool([self._patch(dc)]).get_contents())

    def test_selected_contents(self):
        """A selection's contents refuse them, never stating wrapped ends."""
        both(
            lambda dc: (
                dc.spool([self._patch(dc)])
                .select(x=(0, 1), samples=True)
                .get_contents()
            )
        )


class TestWideSteps:
    """A time step past float64's integers keeps its nanoseconds."""

    def test_chunk_plan(self):
        """Members and outputs state the step stated."""

        def plan(dc):
            planned = dc.spool(_wide(dc)).chunk_plan(time=None)
            return planned.members["time_step"], planned.outputs["time_step"]

        both(plan)

    def test_chunk_windows(self):
        """Windows one step long hold the samples dascore's hold."""
        both(lambda dc: list(dc.spool(_wide(dc)).chunk(time=WIDE, keep_partial=True)))

    def test_coverage_takes_the_lower_middle_step(self):
        """Steps a float ties report the lower middle of their ticks."""

        def coverage(dc):
            patches = []
            for start, step in ((T0, WIDE), (T0 + 10 * (WIDE - 1), WIDE - 1)):
                time = dc.get_coord(start=start, step=step, shape=(3,))
                patches.append(
                    dc.Patch(data=np.zeros(3), coords={"time": time}, dims=("time",))
                )
            return dc.spool(patches).get_coverage("time")

        both(coverage)

    @pytest.mark.parametrize("report", ["get_coverage", "get_gaps"])
    def test_reports(self, report):
        """Reports of a gap between two patches state the step stated."""
        both(
            lambda dc: getattr(dc.spool(_wide(dc, (0, 5))), report)("time")["time_step"]
        )


class TestReportOrder:
    """Cells sharing a least envelope order by the envelopes grouped by."""

    def test_by_distance_min(self):
        """Group ids follow distance_min, not the patches' order."""

        def coverage(dc):
            patches = []
            for distance in ([20.0, 21.0], [10.0, 11.0]):
                coords = {"time": np.array([0.0, 1.0]), "distance": np.array(distance)}
                patch = dc.Patch(
                    data=np.zeros((2, 2)), coords=coords, dims=("time", "distance")
                )
                patches.append(patch)
            return dc.spool(patches).get_coverage("time", group="distance_min")

        both(coverage)

    def test_by_a_time_envelope(self):
        """Times order as the frame's timestamps print, not as their ticks."""

        def coverage(dc):
            patches = []
            for sec in (10, 2):
                x = np.array([sec, sec + 1], dtype="datetime64[s]")
                coords = {"time": np.array([0.0, 1.0]), "x": ("time", x)}
                patches.append(
                    dc.Patch(data=np.zeros(2), coords=coords, dims=("time",))
                )
            return dc.spool(patches).get_coverage("time", group="x_min")

        both(coverage)


class TestSourceGroups:
    """A group may not name a source column, which planning frames lack."""

    @pytest.mark.parametrize("group", ["source_path", "source_format"])
    @pytest.mark.parametrize(
        "verb",
        [
            lambda spool, group: spool.chunk(time=None, group=group),
            lambda spool, group: spool.get_coverage("time", group=group),
            lambda spool, group: spool.get_gaps("time", group=group),
        ],
    )
    def test_refused(self, tmp_path, group, verb):
        """A chunk and the reports refuse it, as dascore's do."""

        def grouped(dc):
            folder = tmp_path / dc.__name__
            folder.mkdir(exist_ok=True)
            dascore.get_example_patch().io.write(folder / "one.h5", "DASDAE")
            return verb(dc.spool(folder).update(), group)

        both(grouped)
