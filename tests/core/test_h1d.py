"""
Boundary tests for the last dascore-suite bugs with daso3 in dascore's place
(H1d): each compares daso3 with dascore at the pin.
"""

from decimal import Decimal

import dascore
import numpy as np
import pytest

from boundary import both


class TestMessages:
    """What a refused input says, and an input whose id cannot be derived."""

    @pytest.mark.parametrize("given", [1.2, {"a": 1}, np.zeros(3), iter([])])
    def test_spool_of_an_unsupported_type(self, given):
        """A type no spool is built from is refused as dascore refuses it."""
        both(lambda dc: dc.spool(given))

    @pytest.mark.parametrize("kind", [Decimal, float])
    def test_read_bounded_by_an_object_array(self, kind):
        """An object array of positions selects them; Decimals give no id."""
        path = dascore.utils.downloader.fetch("terra15_das_1_trimmed.hdf5")
        values = dascore.read(path)[0].get_array("distance")[:6:2]
        bound = np.array([kind(float(x)) for x in values], dtype=object)

        def read(dc):
            patch = dc.read(path, distance=bound)[0]
            return patch.shape, patch.get_array("distance")

        both(read)

    def test_select_by_an_object_array(self):
        """A patch selects the labels an object array of numbers holds."""
        bound = np.array([Decimal(2), 4.0, Decimal("5.5")], dtype=object)
        both(lambda dc: dc.get_example_patch().select(distance=bound).shape)

