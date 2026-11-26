"""
Boundary tests for the scope items Derrick settled (H2): each compares
daso3 with dascore at the pin, through the public names they reach.
"""

import types

import dascore
import numpy as np

import daso3
from boundary import both


class TestImportPaths:
    """`dc.core.coords` names daso3's coordinates; `dc.core.spool` is a module."""

    def test_coords_module_holds_daso3s_classes(self):
        """The coordinate names daso3 defines are daso3's under `core.coords`."""
        coords = daso3.core.coords
        assert coords.NumericCoord is daso3.NumericCoord
        assert coords.CoordString is daso3.CoordString
        assert coords.CoordSummary is daso3.CoordSummary
        assert coords.get_coord is daso3.get_coord
        assert coords.concat_coords is daso3.concat_coords

    def test_coords_module_forwards_the_rest(self):
        """A name daso3 does not define is dascore's own."""
        assert daso3.core.coords.Grid is dascore.core.coords.Grid
        assert daso3.core.coords.BaseCoord is dascore.core.coords.BaseCoord

    def test_concat_through_the_module(self):
        """`dc.core.coords.concat_coords` joins as dascore's does."""

        def joined(dc):
            first = dc.get_coord(start=0, stop=10, step=1)
            second = dc.get_coord(data=np.array([10, 12, 15]))
            return dc.core.coords.concat_coords(first, second)

        both(joined)

    def test_spool_is_a_module(self):
        """`dc.core.spool` is the module, holding daso3's spool names."""
        module = daso3.core.spool
        assert isinstance(module, types.ModuleType)
        assert module.Spool is daso3.Spool
        assert module.spool is daso3.spool
        assert module.BaseSpool is daso3.BaseSpool
