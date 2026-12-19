"""
dascore's patches, managers and coordinates become dasrust's without copying,
but for stored labels, which another reference to dascore's arrays could
write (docs/design/coordinates.md §5).
"""

import dascore
import numpy as np
import pytest

import dasrust
from boundary import both


def _patch():
    """The example patch of dascore, with a stored-labels rider and text labels."""
    patch = dascore.get_example_patch()
    n = len(patch.get_coord("distance"))
    labels = np.cumsum(np.random.default_rng(0).random(n) + 0.5)
    return patch.update_coords(
        lat=("distance", labels), names=("distance", np.array(["a"] * n))
    )


def _trusted(ident: str):
    """A dascore coordinate whose source is keyed by an id nothing hashed."""
    labels = np.array([0.0, 1.0, 3.0, 7.0])
    dump = dascore.core.get_coord(data=labels).model_dump()
    (old,) = dump["sources"]
    dump["sources"] = {ident: dump["sources"][old]}
    dump["runs"] = tuple({**dict(r), "id": ident} for r in dump["runs"])
    return dascore.core.get_coord(**dump)


class TestNothingCopied:
    """Data, attrs and source are the dascore objects' own; labels match."""

    def test_patch(self):
        """A patch keeps its data, attrs and source by reference."""
        patch = _patch()
        out = dasrust._engine.from_dascore(patch)
        assert type(out) is dasrust.Patch
        assert out.data is patch.data and out.attrs is patch.attrs
        assert out._source is patch._source

    @pytest.mark.parametrize("name", ["lat", "time", "names"])
    def test_coordinates(self, name):
        """Stored labels are copies of dascore's; ids and labels match."""
        patch = _patch()
        theirs, ours = (
            patch.get_coord(name),
            dasrust._engine.from_dascore(patch).get_coord(name),
        )
        assert ours.data_id == theirs.data_id
        if name == "lat":
            assert not np.shares_memory(ours.values, theirs.values)
        assert np.array_equal(ours.values, theirs.values)

    def test_ids_are_trusted(self):
        """A source's id is kept, not hashed again from its labels."""
        coord = _trusted("trusted")
        cm = dascore.core.CoordManager(
            dims=("x",), coord_map={"x": coord}, dim_map={"x": ("x",)}
        )
        out = dasrust.get_coord_manager(cm).get_coord("x")
        assert out.data_id == coord.data_id
        assert out.data_id != dasrust.core.get_coord(data=coord.values).data_id


class TestEntryPoints:
    """dasrust's entry points take dascore's objects and give dasrust's."""

    @pytest.mark.parametrize(
        "make",
        [
            lambda dc, p: dc.Patch(p),
            lambda dc, p: dc.Patch(data=p.data, coords=p.coords),
            lambda dc, p: dc.Patch(data=p.data, coords=dict(p.coords), dims=p.dims),
            lambda dc, p: dc.PatchMeta(coords=p.coords, dtype=p.dtype),
            lambda dc, p: dc.get_example_patch().update(coords=p.coords),
            lambda dc, p: dc.get_example_patch().update_coords(time=p.coords.time),
            lambda dc, p: dc.get_coord_manager(p.coords),
            lambda dc, p: dc.core.get_coord(data=p.get_coord("lat")),
        ],
    )
    def test_dascore_inputs(self, make):
        """The same dascore input through each library."""
        patch = _patch()
        both(lambda dc: make(dc, patch))
