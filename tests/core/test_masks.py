"""
Several selectors on one dimension of a patch: each is read on the patch as it
was given, and the samples that all of them keep remain.
"""

import dascore
import numpy as np
import pytest
from dascore.units import percent

import dasrust
from boundary import both

N = 30
NEAR = np.arange(N) < 10
GOOD = np.arange(N) % 5 >= 2

BESIDE = {
    "range, mask": {"distance": (0, 9), "quality": GOOD},
    "masks": {"distance": NEAR, "quality": GOOD},
    "mask, range": {"distance": NEAR, "quality": (2, None)},
    "text, mask": {"area": "tun*", "quality": GOOD},
    "array, mask": {"distance": np.array([3.0, 4.0, 5.0, 12.0]), "quality": GOOD},
    "three": {"area": "tunnel", "distance": np.arange(N) > 3, "quality": GOOD},
    "none left": {"distance": (100, None), "quality": GOOD},
    "both dimensions": {
        **{"distance": NEAR, "quality": GOOD},
        **{"count": np.arange(8) < 6, "time": np.arange(8) > 2},
    },
}
OTHER_LENGTHS = {
    "alone": {"quality": GOOD[:-1]},
    "beside a range": {"distance": (0, 9), "quality": GOOD[:-1]},
    "of what is left": {"distance": NEAR, "quality": GOOD[NEAR]},
    "two dimensions": {"quality": GOOD[None]},
}


@pytest.fixture(scope="module")
def path(tmp_path_factory):
    """A patch with coordinates named before and after their dimension."""
    coords = {
        "distance": np.arange(N) * 1.0,
        "time": np.arange(8) * np.timedelta64(1, "s"),
        "area": ("distance", np.where(NEAR, "tunnel", "field")),
        "quality": ("distance", np.arange(N) % 5),
        "count": ("time", np.arange(8)),
    }
    data = np.arange(N * 8.0).reshape(N, 8)
    out = tmp_path_factory.mktemp("masks") / "one.h5"
    patch = dascore.Patch(data=data, coords=coords, dims=("distance", "time"))
    patch.io.write(out, "dasdae")
    return out


@pytest.fixture(params=["eager", "lazy"])
def patch(path, request):
    """The patch of either library, its data read or pending."""
    if request.param == "eager":
        return lambda dc: dc.read(path)[0]
    return lambda dc: dc.spool(path)[0]


class TestMasks:
    """Boolean masks beside other selectors of their dimension."""

    @pytest.mark.parametrize("operation", ["select", "unselect"])
    @pytest.mark.parametrize("queries", BESIDE.values(), ids=BESIDE)
    def test_beside_others(self, patch, queries, operation):
        """What is left is what each of them leaves alone."""
        out = both(lambda dc: getattr(patch(dc), operation)(**queries))
        assert out.error is None
        held = patch(dasrust)
        alone = [getattr(held, operation)(**{k: v}) for k, v in queries.items()]
        for dim in held.dims:
            left = [set(p.get_array(dim).tolist()) for p in alone]
            kept = set(out.value.get_array(dim).tolist())
            assert kept == set.intersection(*left)

    @pytest.mark.parametrize("queries", OTHER_LENGTHS.values(), ids=OTHER_LENGTHS)
    def test_another_length(self, patch, queries):
        """Refused with the coordinate and both lengths."""
        out = both(lambda dc: patch(dc).select(**queries))
        assert type(out.error) is IndexError
        assert "mask for coordinate 'quality' has shape" in str(out.error)

    def test_percent(self, patch):
        """Counted from the ends of its coordinate, so alone on a dimension."""
        half = (50 * percent, None)
        out = both(lambda dc: patch(dc).select(distance=half, count=(1, 5)))
        assert out.error is None
        out = both(lambda dc: patch(dc).select(distance=half, quality=GOOD))
        assert "some coords share a dimension" in str(out.error)
