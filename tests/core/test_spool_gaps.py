"""
Spool behaviours found apart from the chains, each against dascore: how
the contents type the envelopes of a coordinate held in several kinds.
"""

import numpy as np
import pytest

from boundary import both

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
