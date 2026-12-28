"""
Positions of spools whose replay drops rows their candidates keep.

A value range after a sample range, or one landing in a hole between a
coordinate's runs, drops rows only the replay sees. Positions are of the rows
kept, as `len` counts them, so slices, masks, integer arrays and splits hold
the patches iteration gives, in both libraries.
"""

import pickle
import tempfile
from pathlib import Path
from typing import ClassVar

import dascore
import numpy as np
import pytest

import dasrust
from boundary import assert_same, both, run

SECOND = np.timedelta64(1000, "ms")

# Each route's patches, as label ranges or runs of them, and the selections
# whose replay alone drops patch B, as (bounds, how): samples (True), values
# (False), or values in units, on labels without them. A and C are kept, and
# in the emptied spools nothing is.
ROUTES = {
    "after samples": (
        {"A": range(0, 10), "B": range(5, 15), "C": range(-1, 9)},
        [((5, None), True), ((0, 9), False)],
    ),
    "in a hole": (
        {"A": range(4, 7), "B": [range(0, 3), range(10, 13)], "C": range(3, 6)},
        [((4, 6), False)],
    ),
    "in units": (
        {"A": range(20, 30), "B": range(0, 10), "C": range(25, 35)},
        [((20, 29), "m")],
    ),
}
EMPTIED = {
    "after samples": (
        {"A": range(0, 10), "B": range(5, 15)},
        [((8, None), True), ((0, 4), False)],
    ),
    "in a hole": ({"B": [range(0, 3), range(10, 13)]}, [((4, 6), False)]),
    # a range between two samples
    "between samples": ({"A": range(0, 10)}, [((1.2, 1.7), False)]),
}
# B, dropped, presented before C, kept: windows of a whole window.
CHAINED = {
    "in a hole": (
        {"B": [range(0, 3), range(10, 13)], "C": range(4, 7)},
        [((4, 6), False)],
    )
}
# Numbers on `x`, or durations in seconds on `time`.
KINDS = {"numbers": ("x", 1.0), "durations": ("time", SECOND)}
# Each route with each kind its selections take; units bound numbers only.
CASES = [
    (route, kind)
    for route in ROUTES
    for kind in KINDS
    if (route, kind) != ("in units", "durations")
]


def _spool(dc, route, kind="numbers", root=None, routes=ROUTES):
    """
    The route's spool in dc, of patches in memory, or of DASDAE files in a
    folder of its own under `root`. Patch B alone has a second dimension,
    held in two runs, so dascore's count replays on every route.
    """
    labels, steps = routes[route]
    name, unit = KINDS[kind]

    def coord(values, unit=unit):
        if isinstance(values, list):
            return dc.core.concat_coords(*[coord(x, unit) for x in values])
        return dc.get_coord(data=np.asarray(values) * unit)

    patches = []
    for station, values in labels.items():
        x = coord(values)
        coords, dims = {name: x}, (name,)
        if station == "B":
            coords["distance"] = coord([range(0, 2), range(5, 6)], 1.0)
            dims = (name, "distance")
        shape = tuple(len(c) for c in coords.values())
        patch = dc.Patch(data=np.zeros(shape), coords=coords, dims=dims)
        patches.append(patch.update_attrs(station=station))
    spool = dc.spool(patches)
    if root is not None:
        path = Path(tempfile.mkdtemp(prefix=dc.__name__, dir=root))
        for patch in patches:
            patch.io.write(path / f"{patch.attrs.station}.h5", "DASDAE")
        spool = dc.spool(path).update(progress=None)
    for bounds, how in steps:
        scale = dc.get_quantity(how) if isinstance(how, str) else unit
        given = (
            bounds
            if how is True
            else tuple(x if x is None else x * scale for x in bounds)
        )
        spool = spool.select(**{name: given}, samples=how is True)
    return spool


@pytest.fixture(params=["memory", "directory"])
def root(request, tmp_path):
    """Where the spools are held: None in memory, else a folder for files."""
    return tmp_path if request.param == "directory" else None


class TestWhole:
    """Windows of every row, and unselects, are dascore's: members, contents."""

    OPS: ClassVar[dict] = {
        "s[:]": lambda s: s[:],
        "s[::-1]": lambda s: s[::-1],
        "split(size=5)": lambda s: list(s.split(size=5)),
        "split(count=1)": lambda s: list(s.split(count=1)),
        "unselect a kept one": lambda s: s.unselect(station="A"),
        "unselect the dropped one": lambda s: s.unselect(station="B"),
        "unselect none": lambda s: s.unselect(station="Z"),
    }

    @pytest.mark.parametrize("op", OPS)
    @pytest.mark.parametrize(("route", "kind"), CASES)
    def test_as_dascore(self, route, kind, op, root):
        """Each taken from a spool nothing has counted yet."""
        both(lambda dc: self.OPS[op](_spool(dc, route, kind, root)))

    @pytest.mark.parametrize("station", ["A", "C"])
    def test_unselect_of_durations_on_runs(self, station, root):
        """
        A plain range of durations, on a base holding runs, then an unselect
        of a station: none held, or one.
        """

        def run(dc):
            t = np.arange(6) * SECOND
            holed = dc.core.concat_coords(
                dc.get_coord(data=t[:3]), dc.get_coord(data=t[3:] + 3 * SECOND)
            )
            made = [
                dc.Patch(data=np.zeros(6), coords={"time": x}, dims=("time",))
                for x in (holed, t + 2 * SECOND)
            ]
            made = [p.update_attrs(station=s) for p, s in zip(made, "AB", strict=True)]
            spool = dc.spool(made)
            if root is not None:
                path = Path(tempfile.mkdtemp(prefix=dc.__name__, dir=root))
                for patch in made:
                    patch.io.write(path / f"{patch.attrs.station}.h5", "DASDAE")
                spool = dc.spool(path).update(progress=None)
            return spool.select(time=(t[0], t[5])).unselect(station=station)

        both(run)


class TestPicked:
    """Picks of the kept rows hold the patches iteration gives, in order."""

    OPS: ClassVar[dict] = {
        "s[-1:]": (lambda s: s[-1:], [1]),
        "s[:1]": (lambda s: s[:1], [0]),
        "s[1:]": (lambda s: s[1:], [1]),
        "s[::-1]": (lambda s: s[::-1], [1, 0]),
        "s[[1, 0]]": (lambda s: s[[1, 0]], [1, 0]),
        "s[np.array([1])]": (lambda s: s[np.array([1])], [1]),
        "mask of the last": (lambda s: s[np.array([False, True])], [1]),
        "mask of both": (lambda s: s[np.array([True, True])], [0, 1]),
        # past the kept rows
        "s[2:]": (lambda s: s[2:], []),
    }
    SPLITS: ClassVar[dict] = {
        "split(size=1)": (lambda s: s.split(size=1), [[0], [1]]),
        "split(count=2)": (lambda s: s.split(count=2), [[0], [1]]),
        "split(size=2)": (lambda s: s.split(size=2), [[0, 1]]),
    }

    @staticmethod
    def check(found, at, spool, route, kind, root):
        """
        A spool taken from `spool` holds the patches at these positions of
        dascore's iteration, and the rows of `spool`'s contents there.
        """

        def listed():
            return run(
                lambda: [list(_spool(dascore, route, kind, root))[i] for i in at]
            )

        assert_same(listed(), run(lambda: list(found)), listed)
        assert len(found) == len(at)
        assert isinstance(repr(found), str)
        whole = spool.get_contents()
        contents = found.get_contents()
        assert set(contents.columns) <= set(whole.columns)
        # a frame of fewer rows may hold a column in a narrower dtype
        rows = whole.iloc[at][contents.columns].reset_index(drop=True)
        assert_same(
            run(lambda: rows.astype(object)), run(lambda: contents.astype(object))
        )

    @pytest.mark.parametrize("op", [*OPS, *SPLITS])
    @pytest.mark.parametrize(("route", "kind"), CASES)
    def test_as_dascore(self, route, kind, op, root):
        """Each pick and split is dascore's, its contents too."""

        def picked(dc):
            spool = _spool(dc, route, kind, root)
            if op in self.SPLITS:
                return list(self.SPLITS[op][0](spool))
            return self.OPS[op][0](spool)

        both(picked)

    @pytest.mark.parametrize("counted", [False, True])
    @pytest.mark.parametrize("op", OPS)
    @pytest.mark.parametrize(("route", "kind"), CASES)
    def test_picks(self, route, kind, op, counted, root):
        """Each from a spool fresh, or counted first."""
        spool = _spool(dasrust, route, kind, root)
        if counted:
            len(spool)
        pick, at = self.OPS[op]
        self.check(pick(spool), at, spool, route, kind, root)

    @pytest.mark.parametrize("op", SPLITS)
    @pytest.mark.parametrize(("route", "kind"), CASES)
    def test_splits(self, route, kind, op, root):
        """Each window holds the patches at its positions."""
        split, windows = self.SPLITS[op]
        spool = _spool(dasrust, route, kind, root)
        found = list(split(spool))
        assert len(found) == len(windows)
        for window, at in zip(found, windows, strict=True):
            self.check(window, at, spool, route, kind, root)


class TestChained:
    """
    Windows of windows are dascore's: members, `len` and contents.
    """

    WHOLE: ClassVar[dict] = {
        "s[:][:]": lambda s: s[:][:],
        "s[::-1][::-1]": lambda s: s[::-1][::-1],
        "s[:].split(count=1)": lambda s: list(s[:].split(count=1)),
        "split(count=1) then [:]": lambda s: next(iter(s.split(count=1)))[:],
    }
    # of B, dropped, before C, kept
    AFTER: ClassVar[dict] = {
        "s[:][-2:-1]": lambda s: s[:][-2:-1],
        "s[:][-1:]": lambda s: s[:][-1:],
        "s[::-1][1:]": lambda s: s[::-1][1:],
        "s[::-1][:1]": lambda s: s[::-1][:1],
        "split(count=1) then [-2:-1]": lambda s: next(iter(s.split(count=1)))[-2:-1],
        "s[:][-2:-1][:]": lambda s: s[:][-2:-1][:],
    }

    @pytest.mark.parametrize("op", WHOLE)
    @pytest.mark.parametrize(("route", "kind"), CASES)
    def test_whole_of_whole(self, route, kind, op, root):
        """Each taken from a spool nothing has counted yet."""
        both(lambda dc: self.WHOLE[op](_spool(dc, route, kind, root)))

    @pytest.mark.parametrize("op", AFTER)
    @pytest.mark.parametrize("kind", KINDS)
    def test_after_a_whole_window(self, kind, op, root):
        """Each taken fresh, then counted, listed and its contents read."""

        def used(dc):
            found = self.AFTER[op](_spool(dc, "in a hole", kind, root, CHAINED))
            return len(found), list(found), found.get_contents()

        both(used)


class TestEmptied:
    """
    Windows of a spool whose replay dropped every row list none, or raise
    where dascore's raise.
    """

    WINDOWS: ClassVar[dict] = {
        "s[:]": lambda s: s[:],
        "s[-1:]": lambda s: s[-1:],
        "s[1:]": lambda s: s[1:],
        "s[5:]": lambda s: s[5:],
        "s[0:0]": lambda s: s[0:0],
    }
    USES: ClassVar[dict] = {
        "len": len,
        "bool": bool,
        "repr": lambda s: isinstance(repr(s), str),
        "get_contents": lambda s: s.get_contents(),
        "list": list,
        "pickle": lambda s: list(pickle.loads(pickle.dumps(s))),
        "chunk": lambda s: list(s.chunk(x=None)),
        "select": lambda s: list(s.select(x=(None, None))),
    }

    @pytest.mark.parametrize("use", USES)
    @pytest.mark.parametrize("window", WINDOWS)
    @pytest.mark.parametrize("route", EMPTIED)
    def test_as_dascore(self, route, window, use, root):
        """Each window taken fresh, then used once."""

        def used(dc):
            spool = _spool(dc, route, "numbers", root, EMPTIED)
            return self.USES[use](self.WINDOWS[window](spool))

        both(used)

    @pytest.mark.parametrize("window", WINDOWS)
    @pytest.mark.parametrize("route", EMPTIED)
    def test_durations(self, route, window, root):
        """Those of durations list none."""

        def left(dc):
            spool = _spool(dc, route, "durations", root, EMPTIED)
            spool = self.WINDOWS[window](spool)
            return list(spool), spool.get_contents()

        patches, contents = both(left).value
        assert patches == [] and contents.empty
