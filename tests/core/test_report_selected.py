"""Gap reports count the labels that a selection keeps, as the patches hold them."""

from itertools import product

import dascore
import numpy as np
import pytest

import dasrust
from boundary import both

T0 = np.datetime64("2024-01-01", "ns")
LABELS = {
    "even": lambda k: 12.0 * k + np.arange(12.0),
    "holed": lambda k: 24.0 * k + np.arange(12.0) + 5 * (np.arange(12) > 6),
    "uneven": lambda k: 24.0 * k + np.array([0, 1, 2.5, 3, 4, 6, 7, 8, 9, 10, 11, 14]),
    "time": lambda k: T0 + (12 * k + np.arange(12)) * 10**9,
    "turned": lambda k: (12.0 * k + np.arange(12.0))[::-1],
}
STATIONS = {
    "blocks": np.repeat(["AA", "BB", "CC"], 4),
    "in turn": np.tile(["AA", "BB", "CC"], 4),
}
SELECTIONS = {
    "text": [{"station": "AA"}],
    "texts": [{"station": np.array(["AA", "CC"])}],
    "a glob": [{"station": "[BC]*"}],
    "none of them": [{"station": "CC", "samples": False}, {"flag": (0, 0)}],
    "a rider": [{"flag": (1, 1)}],
    "a window": [{"x": 0.3}],
    "a window of one station": [{"station": "BB"}, {"x": 0.3}],
    "samples": [{"x": (2, -3), "samples": True}],
    "samples of one station": [{"x": (1, 7), "samples": True}, {"station": "AA"}],
}
VIEWS = {
    "as given": lambda s: s,
    "merged": lambda s: s.chunk(x=None),
    "united": lambda s: s[:2] + s[2:],
}


def _patch(k, labels, stations):
    """One patch of three stations, over which the next ones follow."""
    x = LABELS[labels](k)
    coords = {
        "x": x,
        "y": np.arange(2.0),
        "station": ("x", STATIONS[stations]),
        "flag": ("x", (np.arange(12) + k) % 4 // 2),
    }
    return dascore.Patch(np.zeros((12, 2)), coords=coords, dims=("x", "y"))


def _narrowed(spool, labels, steps):
    """The spool after these selections, a fraction one of the range it holds."""
    ends = LABELS[labels](0), LABELS[labels](2)
    low, high = min(x.min() for x in ends), max(x.max() for x in ends)
    for step in steps:
        if "x" in step and not isinstance(step["x"], tuple):
            step = {"x": (low + (high - low) * step["x"], high - (high - low) * 0.1)}
        spool = spool.select(**step)
    return spool


@pytest.mark.parametrize("source", ["memory", "directory"])
@pytest.mark.parametrize("stations", STATIONS)
@pytest.mark.parametrize("labels", LABELS)
@pytest.mark.parametrize("view", VIEWS)
def test_reports_after_a_selection(tmp_path, source, stations, labels, view):
    """Both reports, along the dimension cut and across it."""
    patches = [_patch(k, labels, stations) for k in range(3)]

    def made(dc):
        if source == "memory":
            return dc.spool([p.new() for p in patches])
        root = tmp_path / dc.__name__
        root.mkdir()
        for k, patch in enumerate(patches):
            dascore.write(patch, root / f"{k}.h5", "DASDAE")
        return dc.spool(root).update(progress=None)

    def reported(dc):
        spool = VIEWS[view](made(dc))
        views = [_narrowed(spool, labels, steps) for steps in SELECTIONS.values()]
        reports = (dc.Spool.get_gaps, dc.Spool.get_coverage)
        return [f(v, dim) for v, f, dim in product(views, reports, ("x", "y"))]

    assert both(reported).error is None


def test_no_file_is_read_where_the_index_tells(tmp_path):
    """A report of files that are gone is what it was, but where a selection by
    text leaves labels that only they tell.
    """
    dascore.write(_patch(0, "even", "in turn"), tmp_path / "0.h5", "DASDAE")
    spools = {
        dc.__name__: dc.spool(tmp_path).update(progress=None)
        for dc in (dascore, dasrust)
    }
    (tmp_path / "0.h5").unlink()
    for query in ({}, {"x": (1, 6)}):
        found = both(
            lambda dc, query=query: [
                getattr(spools[dc.__name__].select(**query), report)("x")
                for report in ("get_gaps", "get_coverage")
            ]
        )
        assert found.error is None and len(found.value[1]) == 1
    text = both(lambda dc: spools[dc.__name__].select(station="AA").get_gaps("x"))
    assert isinstance(text.error, FileNotFoundError)
