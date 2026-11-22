"""
Spool behaviours found apart from the chains, each against dascore: how
the contents type the envelopes of a coordinate held in several kinds,
and where the attrs named as a contents column are warned of.
"""

import pickle

import numpy as np
import pytest

from boundary import both
from h5edits import edited, set_attr

SECOND = np.timedelta64(1, "s")
TIMES = {
    "durations": lambda: np.arange(5) * SECOND,
    "stepless_durations": lambda: np.array([0, 1, 3, 4, 7]) * SECOND,
    "numbers": lambda: np.arange(5.0) + 20,
    "stepless_numbers": lambda: np.array([0.0, 1.0, 3.0, 4.0, 7.0]),
    "datetimes": lambda: np.datetime64("2024-01-01", "ns") + np.arange(5) * SECOND,
    "no_datetimes": lambda: np.array([], dtype="datetime64[ns]"),
}


def _patch(dc, kind, k):
    """A patch timed in `kind`, or without time where None, tagged `k`."""
    attrs = {"tag": f"t{k}"}
    if kind is None:
        coords = {"distance": np.arange(3.0)}
        return dc.Patch(
            data=np.zeros(3), coords=coords, dims=("distance",), attrs=attrs
        )
    time = TIMES[kind]()
    coords = {"time": time}
    return dc.Patch(
        data=np.zeros(len(time)), coords=coords, dims=("time",), attrs=attrs
    )


def _times(spool):
    """The time envelopes a spool's contents show."""
    contents = spool.get_contents()
    return contents[["time_min", "time_max", "time_step"]]


SELECTIONS = {
    "none": None,
    "samples": ({"time": (1, None)}, {"samples": True}),
    "samples_back": ({"time": (None, -2)}, {"samples": True}),
    "relative": ({"time": (1, None)}, {"relative": True}),
    "first_tag": ({"tag": "t0"}, {}),
    "second_tag": ({"tag": "t1"}, {}),
}


class TestKinds:
    """Envelopes of time held in several kinds are typed as dascore's frame
    types them: by the values the rows give each column, then, after a
    selection, each kind's rows in their own dtype.
    """

    @pytest.mark.parametrize("selection", sorted(SELECTIONS))
    @pytest.mark.parametrize(
        "kinds",
        [
            ("durations", "stepless_numbers"),
            ("stepless_durations",),
            ("durations", "stepless_durations"),
            ("durations", "numbers", None),
            ("stepless_numbers", None),
            ("numbers", "durations", "stepless_durations"),
            ("no_datetimes",),
            ("no_datetimes", "numbers"),
            ("datetimes", "stepless_numbers", None),
        ],
    )
    def test_contents(self, kinds, selection):
        """Each column's dtype and nulls, selected or not, and the patches."""
        if selection.startswith("samples") or selection == "relative":
            if kinds == ("durations", "stepless_numbers"):
                pytest.skip("a deviation: test_deviations.py::TestContents")

        def run(dc):
            spool = dc.spool([_patch(dc, kind, k) for k, kind in enumerate(kinds)])
            if (chosen := SELECTIONS[selection]) is not None:
                spool = spool.select(**chosen[0], **chosen[1])
            return _times(spool), list(spool)

        both(run)


def _colliding(dc):
    """A patch along x, and one along time stating an attr `x_min`."""
    along_x = dc.Patch(data=np.zeros(3), coords={"x": np.arange(3.0)}, dims=("x",))
    along_time = dc.Patch(
        data=np.zeros(3),
        coords={"time": np.arange(3.0)},
        dims=("time",),
        attrs={"x_min": 4.0, "tag": "a"},
    )
    return dc.spool([along_x, along_time])


class TestCollidingAttrs:
    """An attr named as a contents column is warned of wherever dascore's
    spool builds its contents to read or plan its rows, once per spool.
    """

    @pytest.mark.parametrize(
        "steps",
        [
            lambda s: list(s),
            lambda s: s[0],
            lambda s: list(s[0:1]),
            lambda s: (len(s.select(tag="a")), list(s)),
            lambda s: list(s.sort("time")),
            lambda s: s.concatenate(time=None).get_contents(),
            lambda s: list(s.chunk(time=None, on_missing_dim="drop")),
            lambda s: s.load(),
            lambda s: [list(x) for x in s.split(size=1)],
            lambda s: (s.select(tag="a") + s).get_contents(),
            lambda s: list(pickle.loads(pickle.dumps(s.select(tag="a")))),
            lambda s: (s.get_contents(), list(s), s.get_patch_names()),
        ],
        ids=[
            "iterated",
            "indexed",
            "slice_iterated",
            "root_after_a_view",
            "sorted_iterated",
            "concatenated",
            "chunked",
            "loaded",
            "split",
            "union_of_a_view",
            "view_pickled",
            "contents_then_rows",
        ],
    )
    def test_memory(self, steps):
        """A spool of patches in memory."""
        both(lambda dc: steps(_colliding(dc)))

    @pytest.mark.parametrize(
        "steps",
        [
            lambda s: list(s),
            lambda s: s[-1],
            lambda s: list(s.select(time=(None, None))),
            lambda s: list(s.chunk(time=None)),
            lambda s: s.concatenate(time=None).get_contents(),
            lambda s: s.load(),
        ],
        ids=[
            "iterated",
            "indexed",
            "selected_iterated",
            "chunked",
            "concatenated",
            "loaded",
        ],
    )
    def test_file(self, tmp_path, steps):
        """A spool of a file whose root states `time_units`."""
        path = edited(tmp_path, "h5_simple_2.h5", set_attr("/", "time_units", "s"))
        both(lambda dc: steps(dc.spool(path)))
