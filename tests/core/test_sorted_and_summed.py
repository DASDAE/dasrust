"""
The order of sorted spools and of sums, and the names a pickled spool knows,
as in dascore (DASDAE/dascore#2058).
"""

import pickle

import numpy as np
import pytest

import dasrust
from boundary import both

TAGS = "badcab"


def _patches(dc, first=0, units="m"):
    """Six patches along `x`, out of order, tagged."""
    made = []
    for k, tag in enumerate(TAGS):
        x = dc.get_coord(data=np.arange(4.0) + 10 * ((5 * k) % 6), units=units)
        coords = {"x": x, "flag": ("x", np.arange(4) % 2)}
        patch = dc.Patch(np.arange(4) + 10 * (first + k), coords=coords, dims=("x",))
        made.append(patch.update_attrs(tag=tag))
    return made


def _spool(dc, where, path, first=0):
    """The patches in memory, in a folder of files or in one file."""
    patches = _patches(dc, first)
    if where == "memory":
        return dc.spool(patches)
    folder = path / f"{dc.__name__}_{first}"
    folder.mkdir()
    if where == "file":
        dc.write(dc.spool(patches), folder / "all.h5", "dasdae")
    for k, patch in enumerate(patches if where == "folder" else ()):
        patch.io.write(folder / f"{k}.h5", "dasdae")
    return dc.spool(folder).update(progress=None)


def _seen(spool):
    """The first sample of each patch, and where the rows say they start."""
    starts = spool.get_contents()["x_min"].tolist() if len(spool) else []
    return len(spool), [int(p.data[0]) for p in spool], starts


ORDERED = {
    "sorted": lambda s: s.sort("tag"),
    "by_label": lambda s: s.sort("x"),
    "reversed": lambda s: s.sort("tag")[::-1],
    "part_reversed": lambda s: s.sort("tag")[4:1:-1],
    "positions": lambda s: s.sort("tag")[np.array([3, 0, 5])],
    "mask": lambda s: s.sort("tag")[np.arange(6) % 2 == 0],
    "sorted_again": lambda s: s.sort("tag")[::-1].sort("x"),
    "ranged": lambda s: s.sort("tag").select(x=(1, 32))[::-1],
    "flagged": lambda s: s.sort("tag").select(flag=(1, 1)),
    "selected": lambda s: s[::-1].select(tag=["a", "b"]),
}


@pytest.mark.parametrize("where", ["memory", "folder", "file"])
class TestOrder:
    """A slice, positions or a sum keep the order asked for last."""

    @pytest.mark.parametrize("order", ORDERED.values(), ids=ORDERED)
    def test_kept(self, order, where, tmp_path):
        """In the spool, its pickled copy, and sums from either side."""

        def seen(dc):
            spool = order(_spool(dc, where, tmp_path))
            other = _spool(dc, "memory", tmp_path, first=6)
            copy = pickle.loads(pickle.dumps(spool))
            kept = [spool, copy, spool + other, other + spool, copy + other]
            return [_seen(x) for x in kept]

        assert both(seen).error is None

    def test_a_patch_of_both(self, where, tmp_path):
        """It is there once, at its first place."""

        def seen(dc):
            spool = _spool(dc, where, tmp_path)
            by_tag = spool.sort("tag")
            sums = (by_tag + spool, spool + by_tag, by_tag[::-1][:2] + spool)
            return [_seen(x) for x in sums]

        assert both(seen).error is None

    def test_reversed(self, where, tmp_path):
        """A sorted spool reversed runs from the last tag to the first."""
        spool = _spool(dasrust, where, tmp_path).sort("tag")
        tags = [p.attrs.tag for p in spool]
        assert tags == sorted(TAGS)
        assert [p.attrs.tag for p in spool[::-1]] == tags[::-1]
        summed = spool[::-1] + _spool(dasrust, "memory", tmp_path, first=6)
        assert [p.attrs.tag for p in summed][:6] == tags[::-1]


class TestEmptied:
    """A pickled spool knows the names of the patches it was made of."""

    @pytest.mark.parametrize("where", ["memory", "folder"])
    @pytest.mark.parametrize("name", ["tag", "x", "x_min", "flag", "other"])
    def test_names(self, name, where, tmp_path):
        """It can still be sorted by them, and a selection refuses others."""

        def seen(dc):
            spool = _spool(dc, where, tmp_path).select(tag="none")
            copy = pickle.loads(pickle.dumps(pickle.loads(pickle.dumps(spool))))
            return len(copy.sort(name)), list(copy)

        both(seen)

    def test_selected(self, tmp_path):
        """A range in units, a relative one and one of a name of no patch left."""

        def seen(dc):
            plain = dc.Patch(np.zeros(2), coords={"y": [1, 2]}, dims=("y",))
            spool = dc.spool([*_patches(dc), plain])[:0]
            copy = pickle.loads(pickle.dumps(spool))
            asks = [{"x": (1, 2)}, {"y": (1, 2)}, {"x": (1 * dc.get_unit("km"), None)}]
            found = [len(copy.select(**x)) for x in asks]
            return found, _seen(copy + dc.spool(_patches(dc)))

        assert both(seen).error is None

    def test_it_sorts(self):
        """By a coordinate that no patch left holds."""
        spool = dasrust.spool(_patches(dasrust)).select(tag="none")
        assert len(pickle.loads(pickle.dumps(spool)).sort("x")) == 0
