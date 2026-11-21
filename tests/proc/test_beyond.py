"""Processing beyond the gate that reads coordinates' query conversion."""

import numpy as np
import pytest

from boundary import both


@pytest.mark.parametrize(
    "call",
    [
        lambda p: p.sel(distance=10.4, method="nearest"),
        lambda p: p.line_mute(time=(0, 0.5), distance=(0, 100)),
        lambda p: p.slope_mute(slopes=(1000.0, 3000.0)),
    ],
)
def test_query_values(call):
    """Values given to sel and the mutes convert as dascore converts them."""
    both(lambda dc: call(dc.get_example_patch()))


def test_masked_select():
    """A boolean mask of a dimension selects alike."""
    both(lambda dc: dc.get_example_patch().select(distance=np.arange(300) % 2 == 0))
