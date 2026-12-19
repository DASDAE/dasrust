"""
The spool area review's findings (`.scratch/review-astra-1/spool.md`, R2c),
each a case that failed before its fix.
"""

import gc
import weakref

import dascore
import numpy as np
import pytest
from dascore.extensions import LazyArray as DascoreLazyArray
from dascore.extensions import Recipe

import dasrust
from boundary import both
from dasrust.lazy.array import LazyArray


def _example(dc):
    return dc.spool([dc.get_example_patch()])


def _line(dc):
    return dc.Patch(data=np.arange(3.0), coords={"x": np.arange(3)}, dims=("x",))


def _unread(dc, source):
    """The example patch on a lazy array of `source`, unread."""
    if dc is dasrust:
        lazy = LazyArray(source)
    else:
        lazy = DascoreLazyArray(Recipe.from_source(source))
    base = dc.get_example_patch()
    return dc.Patch(data=lazy, coords=base.coords, dims=base.dims, attrs=base.attrs)


# What a patch holds of a spool of it, by name.
HOLDERS = {
    "spool": lambda s: s,
    "view": lambda s: s.select(x=(0, 1)),
    "spool and view": lambda s: (s, s.select(x=(0, 1))),
    "chunk": lambda s: s.chunk(x=2),
    "fill": lambda s: s.fill_gaps("x"),
    "fill that failed": lambda s: s.fill_gaps("x", conflict=None),
    "chunk of a fill": lambda s: s.fill_gaps("x").chunk(x=2),
    "cut": lambda s: s.cut(x=[[0, 1]]),
    "union": lambda s: s + s.select(x=(0, 1)),
    "snap": lambda s: s.snap_coords("x"),
}


class TestSpool:
    """The spool area's findings."""

    def test_an_open_cut_of_a_scalar_patch(self):
        """A window open on every side reaches a patch of no dimensions:
        dascore's KeyError, where the engine panicked.
        """

        def cut(dc):
            scalar = dc.Patch(data=np.array(1.0), coords={}, dims=())
            return dc.spool([scalar]).cut(time=[[None, None]])

        both(cut)

    def test_equality_reads_no_lazy_data(self, tmp_path):
        """Spools of an unread patch compare its id, reading nothing."""
        path = tmp_path / "gone.h5"
        dascore.write(dascore.get_example_patch(), path, "DASDAE")
        source = dascore.read(path)[0]._source
        path.unlink()

        def equal(dc):
            patch = _unread(dc, source)
            return dc.spool([patch]) == dc.spool([patch])

        assert both(equal).value

    @pytest.mark.parametrize("held", sorted(HOLDERS))
    def test_a_patch_holding_its_spool_is_collected(self, held):
        """A cycle through a memory spool's patches is the collector's."""
        for dc in (dascore, dasrust):
            patch = _line(dc)
            patch.backref = HOLDERS[held](dc.spool([patch]))
            gone = weakref.ref(patch)
            del patch
            gc.collect()
            assert gone() is None, dc.__name__

    def test_what_others_hold_outlives_a_collection(self):
        """A collection frees nothing a live spool reaches (the counterpart
        review): views and plans of a spool dropped still load its patch.
        """
        spool = dasrust.spool([_line(dasrust)])
        held = {k: make(spool) for k, make in HOLDERS.items() if "failed" not in k}
        del spool
        gc.collect()
        for name, made in held.items():
            for one in made if isinstance(made, tuple) else (made,):
                loaded = [p.data for p in one]
                assert loaded, name
                assert all(np.isin(x, np.arange(3.0)).all() for x in loaded), name

    def test_an_explicit_conflict_of_none_is_refused(self):
        """None is no conflict policy, as dascore's validator says: at once
        for concatenate, when the fill is first asked for for fill_gaps.
        """
        both(lambda dc: _example(dc).concatenate(time=None, conflict=None))

        def asked(dc):
            filled = _example(dc).fill_gaps("time", conflict=None)
            with pytest.raises(dascore.exceptions.ParameterError) as error:
                len(filled)
            return str(error.value)

        both(asked)
