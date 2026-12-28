"""Coordinates whose names start with an underscore: a plan's rows hold them, as
those of any other name, the table of contents does not show them.
"""

import pickle

import numpy as np
import pytest
from dascore.exceptions import InvalidSpoolQueryError

import dasrust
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
    "report": lambda s: s if len(s.get_gaps()) + len(s.get_coverage()) else s[:0],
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


ALONG = {
    "windows": lambda s, n: s.chunk(time=2).select(**{n: (1, 2)}),
    "merge": lambda s, n: s.chunk(time=None).select(**{n: (1, 2)}),
    "fill": lambda s, n: s.fill_gaps(time=None).select(**{n: (1, 2)}),
    "concatenate": lambda s, n: s.concatenate(time=None).select(**{n: (1, 2)}),
    "union": lambda s, n: (s[:1].chunk(time=2) + s[1:]).select(**{n: (1, 2)}),
    "cut": lambda s, n: s.cut(time=[[1, 5]]).select(**{n: (1, 2)}),
    "cut along it": lambda s, n: s.cut(**{n: [[1, 2]]}),
    "windows along it": lambda s, n: s.chunk(time=2).chunk(**{n: 2}),
    "sort": lambda s, n: s.chunk(time=2).sort(n),
    "to_xarray": lambda s, n: s.io.to_xarray("time").leaves,
}


@pytest.mark.parametrize("where", ["memory", "files"])
@pytest.mark.parametrize("chain", ALONG)
def test_a_dimension(chain, where, tmp_path):
    """One named so gives what one of any other name gives; dascore loses
    patches after some of these.
    """
    found = []
    for name in ("_x", "x"):
        patches = []
        for start in (0, 4):
            coords = {name: np.array([1.0, 2.0, 3.0]), "time": np.arange(4.0) + start}
            data = np.arange(12.0).reshape(3, 4) + 100 * start
            patches.append(dasrust.Patch(data, coords=coords, dims=(name, "time")))
        spool = dasrust.spool(patches)
        if where == "files":
            spool = _folder_of(dasrust, patches, tmp_path)
        out = ALONG[chain](spool, name)
        if chain == "to_xarray":
            found.append([x["data"].values.tolist() for x in out])
        else:
            assert len(out)
            found.append([(p.data.tolist(), p.get_array(name).tolist()) for p in out])
    assert found[0] == found[1]


@pytest.mark.parametrize(
    "joined",
    [
        lambda s: s.concatenate(time=None),
        lambda s: s[:1].concatenate(time=None),
        lambda s: s.concatenate(time=1),
        lambda s: s.chunk(time=None, conflict="keep_first"),
    ],
)
def test_one_that_joining_dropped(joined):
    """A selection by one that the joined patch lost is refused, where dascore
    gives every sample.
    """
    patches = [_patch(dasrust, 0, [1, 1, 0]), _patch(dasrust, 4, [0, 1, 0])]
    spool = joined(dasrust.spool(patches))
    assert "_flag" not in spool[0].coords.coord_map
    with pytest.raises(InvalidSpoolQueryError, match="'_flag' is neither"):
        spool.select(_flag=(1, 1))


def test_a_concatenation_of_one_beside_another():
    """The patch that lost it leaves the selection, and the rest still merge."""
    lone = dasrust.spool([_patch(dasrust, 0, [1, 1, 0])]).concatenate(time=None)
    both = lone + dasrust.spool([_patch(dasrust, 4, [1, 1, 0])])
    chosen = both.select(_flag=(1, 1))
    for spool in (chosen, chosen.chunk(time=None), chosen.fill_gaps(time=None)):
        assert [p.shape for p in spool] == [(2, 4)]
