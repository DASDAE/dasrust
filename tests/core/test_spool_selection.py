"""Selections replayed onto a spool's rows, against dascore."""

import re

import numpy as np
import pytest
from dascore.units import get_quantity

from boundary import both
from core.rider_cases import materialize, rider_chain, run_rider_chain, seen


def _spool(dc, coords, dims=("x",), **attrs):
    """A spool of one patch of zeros on these coordinates."""
    shape = tuple(len(coords[d]) for d in dims)
    patch = dc.Patch(data=np.zeros(shape), coords=coords, dims=dims)
    return dc.spool([patch.update_attrs(**attrs) if attrs else patch])


class TestReview:
    """The selection findings the D3a review left open, each against dascore."""

    @pytest.mark.parametrize("bounds", [(4, 6), (1, 6), (2, 10)])
    def test_ranges_clip_at_runs(self, bounds):
        """A range ending in a hole between runs ends at the runs it reaches."""

        def run(dc):
            parts = [dc.get_coord(data=np.array(x)) for x in ([0, 1, 2], [10, 11, 12])]
            spool = _spool(dc, {"x": dc.core.concat_coords(*parts)})
            return seen(spool.select(x=bounds))

        both(run)

    def test_riders_take_the_samples_kept(self):
        """A coordinate riding a selected dimension ends on the samples kept."""
        coords = {"x": np.arange(5), "y": ("x", np.arange(5) * 10)}
        both(lambda dc: seen(_spool(dc, coords).select(x=(1, 2))))

    @pytest.mark.parametrize("bounds", [(10, 20), (1, 2), (None, -1)])
    def test_relative_after_a_selection(self, bounds):
        """A relative range counts from the ends an earlier selection left."""
        coords = {"x": np.arange(5)}
        both(
            lambda dc: seen(
                _spool(dc, coords).select(x=(1, 4)).select(x=bounds, relative=True)
            )
        )

    @pytest.mark.parametrize("units", ["m", "ft", None])
    @pytest.mark.parametrize("bounds", [(1, 2), (10, 20), (None, -1)])
    def test_relative_quantities(self, units, bounds):
        """Relative bounds of metres resolve in each row's own units."""
        m = get_quantity("m")
        quantities = tuple(None if b is None else b * m for b in bounds)

        def run(dc):
            spool = _spool(dc, {"x": np.arange(5.0)})
            if units:
                spool = dc.spool([p.set_units(x=units) for p in spool])
            return seen(spool.select(x=quantities, relative=True))

        both(run)

    def test_patterns_select_after_the_frame(self):
        """A pattern keeps its matches from a frame of every text candidate."""

        def run(dc):
            keep = _spool(dc, {"x": np.arange(3.0)}, tag="keep")
            drop = _spool(dc, {"y": np.arange(3.0)}, ("y",), tag="drop", gain=3.0)
            return seen(dc.spool([*keep, *drop]).select(tag=re.compile("keep")))

        both(run)


class TestRiders:
    """Seeded selections of coordinates sharing a dimension or on a grid."""

    @pytest.mark.parametrize("case", range(200))
    def test_seeded(self, case):
        """One spool of riders and grids, and up to three selections."""
        patches, steps = rider_chain(case)
        both(run_rider_chain, patches, steps)

    @pytest.mark.parametrize("case", range(20))
    def test_seeded_directory(self, case, tmp_path):
        """The same of the patches' files, read with their reader's hints."""
        patches, steps = rider_chain(case)
        both(run_rider_chain, patches, steps, materialize(patches, tmp_path))
