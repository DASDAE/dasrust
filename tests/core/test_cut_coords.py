"""
Plans over patches that a selection cut along another dimension than the
plan's. Patches the cut leaves alike are planned together, whatever their
sources held, and patches it leaves different stay apart. Each test compares
with dascore.
"""

import warnings

import dascore
import numpy as np
import pytest

import dasrust
from boundary import both
from core.cut_cases import MS, T0, cut_chain, cut_spool, run_cut_chain

SECOND = 1000 * MS
K = np.arange(12.0)

# The channels of two patches, with what rides them.
SOURCES = {
    # another number of channels, the same where they are cut
    "longer": ({"channel": K}, {"channel": np.arange(15.0)}),
    "earlier": ({"channel": K}, {"channel": np.arange(-1.0, 12.0)}),
    "offset": ({"channel": K}, {"channel": K + 0.5}),
    # one channel elsewhere, inside the cut and outside of it
    "inside": ({"channel": K}, {"channel": np.where(K == 5, 5.25, K)}),
    "outside": ({"channel": K}, {"channel": np.where(K == 10, 10.25, K)}),
    "single": tuple({"channel": np.arange(n, dtype="f4") / 10} for n in (12, 15)),
    "text": tuple(
        {"channel": np.array([f"S{x:02d}" for x in range(n)])} for n in (12, 14)
    ),
    # a coordinate beside the channels, equal where it is cut or not
    "rider": (
        {"channel": K, "depth": K**2},
        {"channel": K, "depth": np.where(K > 9, 0, K**2)},
    ),
    "riders": (
        {"channel": K, "depth": K**2},
        {"channel": K, "depth": np.where(K == 5, 26, K**2)},
    ),
    "one rider": ({"channel": K, "depth": K**2}, {"channel": K}),
}
SELECTIONS = {
    "range": lambda x: {"channel": (x[3], x[7])},
    "samples": lambda x: {"channel": (3, 8), "samples": True},
    "picked": lambda x: {"channel": np.array([1, 3, 4]), "samples": True},
    "relative": lambda x: {"channel": (3.0, -4.0), "relative": True},
    "rider": lambda x: {"depth": (9, 49)},
}
PLANS = {
    "merge": lambda s: s.chunk(time=None),
    "drop": lambda s: s.chunk(time=None, conflict="drop"),
    "windows": lambda s: s.chunk(time=4 * SECOND),
    "merged again": lambda s: s.chunk(time=None).chunk(time=None),
    "concatenate": lambda s: s.concatenate(time=None),
    "stack": lambda s: s.concatenate(shot=None),
    "cut": lambda s: s.cut(time=T0 + np.array([[2, 8], [6, 30]]) * SECOND),
    "fill": lambda s: s.fill_gaps(time=5 * SECOND),
}
REPORTS = {"gaps": lambda s: s.get_gaps(), "coverage": lambda s: s.get_coverage()}


def _spool(dc, source, where, root):
    """The first of a source's patches, the second a sample over it, and
    the first again after a gap; ten seconds each.
    """
    # dascore's contents keep ends of a rider it dropped, and it warns of them
    warnings.filterwarnings("ignore", r"Attr\(s\) depth_max")
    first, second = SOURCES[source]
    starts = ((first, 0), (second, 9), (first, 21))
    patches = [{**x, "time": T0 + (n + np.arange(10)) * SECOND} for x, n in starts]
    return cut_spool(dc, patches, where, root)


def _made(name, spool):
    """What a plan of the spool gives, or how it is refused."""
    try:
        if name in REPORTS:
            return REPORTS[name](spool)
        made = PLANS[name](spool)
        rows = len(made) if name == "drop" else made.get_contents()
        return rows, list(made)
    except dascore.exceptions.DASCoreError as error:
        return type(error).__name__, str(error)


class TestPlansOfACut:
    """Plans go by the coordinates a selection leaves on other dimensions."""

    @pytest.mark.parametrize("where", ["memory", "directory", "union"])
    @pytest.mark.parametrize("selection", SELECTIONS)
    @pytest.mark.parametrize("source", SOURCES)
    def test_planned(self, tmp_path, source, selection, where):
        """Every verb and report over patches the selection cut."""

        def run(dc):
            spool = _spool(dc, source, where, tmp_path)
            labels = SOURCES[source][0]["channel"]
            spool = spool.select(**SELECTIONS[selection](labels))
            return {x: _made(x, spool) for x in (*PLANS, *REPORTS)}

        # (chunked again, text cut by position is read)
        both(run, reads=(source, selection, where) == ("text", "samples", "directory"))

    def test_made_alike(self, tmp_path):
        """Files of 12 and of 15 channels cut to the same five are joined."""

        def run(dc):
            spool = _spool(dc, "longer", "directory", tmp_path)
            return [p.shape for p in spool.select(channel=(4, 8)).chunk(time=None)]

        assert both(run).value == [(5, 19), (5, 10)]

    @pytest.mark.parametrize("plan", ["merge", "cut"])
    def test_two_riders(self, plan):
        """A rider that one selection cut, then read for the next, tells what
        its dimension holds no more than the dimension itself does.
        """

        def run(dc):
            patches = []
            for k, start in enumerate((-2, 0)):
                num = np.arange(start, 11.0)
                coords = {
                    "channel": 10 - num * 0.5,
                    "time": T0 + (np.arange(10) + 10 * k) * SECOND,
                    "depth": ("channel", 100 - num),
                    "offset": ("channel", num**2),
                }
                data, dims = np.zeros((len(num), 10)), ("channel", "time")
                patches.append(dc.Patch(data=data, coords=coords, dims=dims))
            spool = dc.spool(patches).select(offset=(8.5, None))
            made = PLANS[plan](spool.select(depth=(94.5, 100.0)))
            return made.get_contents(), [p.shape for p in made]

        assert both(run).error is None

    @pytest.mark.parametrize("first", ["merge", "concatenate"])
    def test_a_step_its_labels_infer(self, first):
        """What a selection left of uneven labels has a step in the rows of a
        plan over a plan, where it is as even as a grid.
        """

        def run(dc):
            labels = np.array([0, 0.1, 0.2, 0.3, 0.42, 0.5])
            coords = {
                "channel": labels,
                "time": T0 + np.arange(10) * SECOND,
                "depth": ("channel", labels**2),
            }
            data, dims = np.zeros((6, 10)), ("channel", "time")
            spool = dc.spool([dc.Patch(data=data, coords=coords, dims=dims)])
            made = PLANS[first](spool.select(depth=(1, 4), samples=True))
            return PLANS["cut"](made).get_contents()

        assert both(run).value["channel_step"].notna().all()

    # the next test's: dasrust states the channels the 77th picks by position
    @pytest.mark.parametrize("case", [x for x in range(90) if x != 77])
    def test_seeded(self, case, tmp_path):
        """Random channels, riders and selections, then two plans."""
        both(run_cut_chain, *cut_chain(case), tmp_path, reads=True)

    def test_text_picked_by_position(self, tmp_path):
        """The contents state the last channel picked, where dascore's state
        the last of all; the patches are the same.
        """
        found = []
        for dc in (dascore, dasrust):
            contents, *plans = run_cut_chain(dc, *cut_chain(77), tmp_path)
            found.append([p for *_, patches in plans for p in patches])
        assert contents["channel_max"].tolist() == ["S09", "S09"]
        theirs, ours = found
        assert len(theirs) == len(ours) > 0
        for a, b in zip(theirs, ours, strict=True):
            np.testing.assert_array_equal(a.data, b.data)
            for name in ("channel", "time", "r0"):
                np.testing.assert_array_equal(a.get_array(name), b.get_array(name))


class TestPlansOfAPlan:
    """A second plan of outputs, some cut by a selection first."""

    @pytest.mark.parametrize("where", ["memory", "directory", "union"])
    @pytest.mark.parametrize("source", SOURCES)
    def test_cut(self, tmp_path, source, where):
        """The members of a plan are cut, so ids and riders are of their files."""

        def run(dc):
            spool = _spool(dc, source, where, tmp_path)
            plans = ("windows", "stack", "cut", "fill")
            return {x: _made("cut", PLANS[x](spool)) for x in plans}

        both(run)

    @pytest.mark.parametrize("plan", ["chunk", "concatenate"])
    @pytest.mark.parametrize("where", ["memory", "directory"])
    def test_members_in_other_units(self, tmp_path, where, plan):
        """The windows are in the units of the output, its members in theirs."""
        labels = {"m": np.arange(5.0), "cm": np.arange(500.0, 1000, 100)}
        time = T0 + np.arange(3) * SECOND

        def run(dc):
            made = [
                {"channel": dc.get_coord(data=x, units=units), "time": time}
                for units, x in labels.items()
            ]
            spool = cut_spool(dc, made, where, tmp_path)
            joined = getattr(spool, plan)(channel=None)
            out = joined.cut(channel=[[2, 7], [6.5, 20], [4.2, 4.8]])
            return out.get_contents(), list(out)

        _, patches = both(run).value
        assert [x.shape for x in patches] == [(6, 3), (3, 3)]

    @pytest.mark.parametrize("sign", [1, -1])
    def test_a_sample_on_the_bound(self, sign):
        """Outputs that overlap share the sample a window ends on, whose label
        is known to rounding.
        """

        def run(dc):
            x = sign * (0.1 * np.arange(7) - 0.3)
            spool = dc.spool([dc.Patch(np.arange(7), coords={"x": x}, dims=("x",))])
            pieces = spool.chunk(x=0.6, overlap=0.1, keep_partial=True)
            ends = {1: (-0.2, 0.3), -1: (-0.3, 0.2)}[sign]
            out = pieces.cut(x=[ends])
            return out.get_contents(), list(out)

        both(run)

    @pytest.mark.parametrize("where", ["memory", "directory"])
    @pytest.mark.parametrize("selection", SELECTIONS)
    @pytest.mark.parametrize("source", ["longer", "riders"])
    def test_selected_between(self, tmp_path, source, selection, where):
        """The second plan goes by what the selection left of each output."""

        def run(dc):
            spool, out = _spool(dc, source, where, tmp_path), {}
            chosen = SELECTIONS[selection](SOURCES[source][0]["channel"])
            for first in ("drop", "windows", "stack", "cut"):
                view = PLANS[first](spool).select(**chosen)
                out |= {(first, x): _made(x, view) for x in ("merge", "cut")}
            return out

        both(run)
