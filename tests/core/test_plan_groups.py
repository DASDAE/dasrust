"""How chunks and reports keep groups of patches apart."""

import numpy as np
import pytest

from boundary import both

T0 = np.datetime64("2024-01-01", "ns")
SECOND = np.timedelta64(1, "s")


def _line(dc, x, tag="a", dims=("x",), attrs=None, **coords):
    """A patch along x, of a tag, with other coordinates."""
    coords = {"x": np.asarray(x)} | coords
    data = np.zeros([len(coords[dim]) for dim in dims]) + float(len(tag))
    data = data + np.arange(len(coords[dims[0]])).reshape(-1, *[1] * (len(dims) - 1))
    attrs = {"tag": tag} | (attrs or {})
    return dc.Patch(data, coords=coords, dims=dims, attrs=attrs)


def _rated(rate, start, tag="a", count=50):
    """What makes a patch at so many samples a unit."""
    return lambda dc: _line(dc, start + np.arange(count) / rate, tag)


def _with(x, tag="a", **coords):
    """What makes a patch along x of these coordinates."""
    return lambda dc: _line(dc, np.asarray(x, float), tag, **coords)


FIVE = np.arange(5.0)
# spools of two groups, one of which once decided how the other merges
GROUPS = {
    "rates": [_rated(10, 0), _rated(9.6, 5), _rated(10.2, 0, "b")],
    "a dimension and a coordinate": [
        _with(FIVE, "b", dims=("x", "depth"), depth=np.arange(3.0)),
        _with(FIVE, depth=("x", FIVE)),
        _with(FIVE[:4] + 5, depth=("x", FIVE[:4] + 5)),
    ],
    "text and numbers": [
        _with(FIVE, "b", aux=("x", np.array(list("abcde")))),
        _with(FIVE, aux=("x", FIVE)),
        _with(FIVE + 5, aux=("x", FIVE)),
    ],
    "text, numbers and none": [
        _with(FIVE, "b", aux=("x", np.array(list("abcde")))),
        _with(FIVE, aux=("x", FIVE)),
        _with(FIVE + 5),
    ],
    "a conflict of one group": [
        _with(FIVE, q=((), 1.0)),
        _with(FIVE + 5),
        _with(FIVE, "b", q=((), "z")),
    ],
}
PLANS = {
    "merge": lambda s: s.chunk(x=None),
    "merge, dropping": lambda s: s.chunk(x=None, conflict="drop"),
    "windows": lambda s: s.chunk(x=2, keep_partial=True, conflict="keep_first"),
    "gaps": lambda s: s.get_gaps("x"),
    "coverage": lambda s: s.get_coverage("x"),
}


def _seen(made):
    """A report, or a spool's contents and patches."""
    return (made.get_contents(), list(made)) if hasattr(made, "get_contents") else made


@pytest.mark.parametrize("plan", PLANS)
@pytest.mark.parametrize("case", GROUPS)
def test_each_group_plans_as_it_does_alone(case, plan):
    """What patches of one group hold decides nothing of another's."""
    both(lambda dc: _seen(PLANS[plan](dc.spool([make(dc) for make in GROUPS[case]]))))


def test_a_plan_of_repeated_labels():
    """Patches whose labels differ, but state no step nor identity once
    planned, are not merged along another dimension.
    """

    def planned(dc):
        patches = []
        for start in (0, 4, 60):
            # ten samples to each whole second
            time = T0 + (start + np.arange(40) // 10) * SECOND
            coords = {"distance": np.arange(6.0), "time": time}
            dims = ("distance", "time")
            patches.append(dc.Patch(np.zeros((6, 40)), coords=coords, dims=dims))
        made = dc.spool(patches).chunk(time=None).chunk(distance=None)
        assert len(made) == 3
        return _seen(made)

    both(planned)
