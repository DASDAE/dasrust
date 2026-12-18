"""What the spool chains, widened over kinds of time, re-chunks and runs
off each other's grids, found dasrust doing apart from dascore, each case
against dascore.
"""

import numpy as np

from boundary import both

SECOND = np.timedelta64(1, "s")


def _patch(dc, time, distance=(0.0, 1.0)):
    """Two channels along these times, or none where `time` is None."""
    if time is None:
        coords, dims = {"distance": list(distance)}, ("distance",)
        return dc.Patch(data=np.zeros(2), coords=coords, dims=dims)
    coords = {"distance": list(distance), "time": time}
    return dc.Patch(
        data=np.zeros((2, len(time))), coords=coords, dims=("distance", "time")
    )


class TestPlans:
    """Chunks and concatenations as dascore plans them."""

    def test_duration_length_on_numbers(self):
        """A duration's length beside number labels is numpy's TypeError."""

        def chunked(dc):
            spool = dc.spool([_patch(dc, np.arange(8) * 3.0)])
            return list(spool.chunk(time=np.timedelta64(1, "ms"), keep_partial=True))

        both(chunked)

    def test_longest_of_a_stepless_stretch(self):
        """No output fed: the longest stretch is the first stepless one,
        as numpy's argmax finds NaN.
        """

        def chunked(dc):
            stepped = _patch(dc, np.arange(4.0))
            stepless = _patch(dc, np.array([20.0, 21.0, 23.0, 27.0]))
            return list(dc.spool([stepped, stepless]).chunk(time=100.0))

        both(chunked)

    def test_gained_dimension_beside_kinds(self):
        """A concatenation's output gaining time, beside rows timed in
        absolute times and numbers, shows NaN for its time.
        """

        def joined(dc):
            dates = np.datetime64("2024-01-01") + np.arange(3) * SECOND
            patches = [_patch(dc, dates), _patch(dc, np.arange(3.0)), _patch(dc, None)]
            return dc.spool(patches).concatenate(time=1).get_contents()

        both(joined)


class TestReports:
    """Coverage as dascore reports it."""

    def test_total_of_a_cell_without_gaps(self):
        """A cell of numbers without gaps beside absolute times totals a
        Python float, its span less itself.
        """

        def covered(dc):
            dates = np.datetime64("2024-01-01") + np.arange(3) * SECOND
            spool = dc.spool([_patch(dc, dates), _patch(dc, np.arange(3.0))])
            return spool.get_coverage()

        both(covered)

    def test_outputs_without_a_time_identity(self):
        """Chunks of stepless time state no identity for it, so a report
        along distance holds them in one cell.
        """

        def covered(dc):
            time = np.array([0.0, 0.1, 0.3, 0.7, 0.8, 1.2])
            spool = dc.spool([_patch(dc, time)]).chunk(time=0.25, keep_partial=True)
            return spool.get_coverage("distance")

        both(covered)
