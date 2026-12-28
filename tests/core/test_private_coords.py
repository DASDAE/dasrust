"""Coordinates whose names start with an underscore: a plan's rows hold them, as
those of any other name, the table of contents does not show them.
"""

import pickle

import numpy as np
import pytest

from boundary import both
from core.test_loaded_selections import _folder_of, _held

FLAGS = {"alike": (4, [1, 1, 0]), "apart": (5, [0, 1, 0]), "other": (4, [0, 1, 0])}
WINDOWS = {"time": 3, "keep_partial": True}
CHAINS = {
    "contents": lambda s: s,
    "range": lambda s: s.select(_flag=(1, 1)),
    "samples": lambda s: s.select(_count=(1, 3), samples=True),
    "merge": lambda s: s.chunk(time=None).select(_count=(2, 5)),
    "keep first": lambda s: s.chunk(time=None, conflict="keep_first"),
    "windows": lambda s: s.chunk(**WINDOWS).select(_flag=(1, 1)),
    "windows of windows": lambda s: (
        s.chunk(**WINDOWS).select(_count=(2, 5)).chunk(time=2, keep_partial=True)
    ),
    "union": lambda s: (s[:1].chunk(time=2) + s[1:]).select(_flag=(1, 1)),
    "chunked union": lambda s: (s[:1].chunk(time=2) + s[1:]).chunk(time=None),
    "concatenate": lambda s: s.concatenate(time=None),
    "fill": lambda s: s.fill_gaps(time=None).select(_count=(2, 5)),
    "cut": lambda s: s.cut(time=[[1, 5]]).select(_flag=(1, 1)),
    "load": lambda s: s.chunk(time=2).load_coords("_flag"),
    "sort": lambda s: s.chunk(time=2).sort("_flag"),
    "pickle": lambda s: pickle.loads(pickle.dumps(s.chunk(**WINDOWS))),
}


def _patch(dc, start, flag):
    """Three stations of four samples, a flag beside each and a count along time."""
    time = np.arange(4.0) + start
    coords = {"station": np.array(["A", "B", "C"]), "time": time}
    coords |= {"_flag": ("station", np.array(flag)), "_count": ("time", time)}
    data = np.arange(12.0).reshape(3, 4) + 100 * start
    return dc.Patch(data, coords=coords, dims=("station", "time"))


@pytest.mark.parametrize("where", ["memory", "files"])
@pytest.mark.parametrize("second", FLAGS)
@pytest.mark.parametrize("chain", CHAINS)
def test_as_dascore(chain, second, where, tmp_path):
    """The same patches after each chain, and no private column."""

    def run(dc):
        patches = [_patch(dc, 0, FLAGS["alike"][1]), _patch(dc, *FLAGS[second])]
        spool = (
            _folder_of(dc, patches, tmp_path) if where == "files" else dc.spool(patches)
        )
        spool = CHAINS[chain](spool)
        assert not [x for x in spool.get_contents().columns if x.startswith("_")]
        return _held(spool)

    both(run)


@pytest.mark.parametrize("name", ["flag", "_flag"])
def test_a_union_keeps_the_patches_of_a_plan(name):
    """Every patch of a union that holds the flag is kept, whatever its name."""

    def run(dc):
        first, second = (_patch(dc, start, [1, 1, 0]) for start in (0, 4))
        patches = [p.rename_coords(_flag=name) for p in (first, second)]
        union = dc.spool(patches[:1]).chunk(time=2) + dc.spool(patches[1:])
        return [p.shape for p in union.select(**{name: (1, 1)})]

    assert both(run).value == [(2, 2), (2, 2), (2, 4)]
