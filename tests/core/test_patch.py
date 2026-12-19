"""dasrust's Patch and PatchMeta: their classes and construction."""

import pickle

import dascore
import numpy as np
import pytest

import dasrust
from boundary import both


def _arrays(dc):
    """The example patch's data, with its coordinates as arrays and a rider."""
    patch = dascore.get_example_patch()
    distance = patch.get_array("distance")
    coords = {
        "time": patch.get_array("time"),
        "distance": distance,
        "lat": ("distance", np.linspace(0, 1, len(distance))),
    }
    return patch.data, coords, ("distance", "time")


class TestClasses:
    """dasrust's classes are dascore's, holding dasrust's manager."""

    def test_subclasses(self):
        """Patch and PatchMeta subclass dascore's, so its checks pass."""
        patch = dasrust.get_example_patch()
        assert isinstance(patch, dascore.Patch) and isinstance(patch, dasrust.Patch)
        assert isinstance(patch.drop_data(), dascore.PatchMeta)

    def test_holds_dasrust_manager_and_dascore_attrs(self):
        """The manager and coordinates are dasrust's; the attrs are dascore's."""
        patch = dasrust.get_example_patch()
        assert type(patch.coords) is dasrust.CoordManager
        assert type(patch.get_coord("time")) is dasrust.NumericCoord
        assert type(patch.attrs) is dascore.PatchAttrs

    def test_metadata_round_trip(self):
        """drop_data gives dasrust metadata, and to_patch gives a dasrust patch back."""
        patch = dasrust.get_example_patch()
        meta = patch.drop_data()
        assert type(meta) is dasrust.PatchMeta
        assert type(meta.coords) is dasrust.CoordManager
        assert type(meta.to_patch(patch.data)) is dasrust.Patch

    def test_bare_metadata_makes_dasrust_patches(self):
        """Metadata built directly makes dasrust patches."""
        patch = dasrust.get_example_patch()
        meta = dasrust.PatchMeta(coords=patch.coords, dtype=patch.dtype)
        assert type(meta.to_patch(patch.data)) is dasrust.Patch

    def test_processing_keeps_the_class(self):
        """A processor run on a dasrust patch gives back a dasrust patch."""
        out = dasrust.get_example_patch().pass_filter(time=(None, 10))
        assert type(out) is dasrust.Patch and type(out.coords) is dasrust.CoordManager

    def test_subclass_stays_a_subclass(self):
        """A subclass of dasrust's Patch comes back that subclass from processing."""

        class Mine(dasrust.Patch):
            pass

        mine = Mine(dasrust.get_example_patch())
        assert type(mine.transpose()) is Mine
        assert type(mine.drop_data().to_patch(mine.data)) is Mine

    def test_pickle(self):
        """A pickled patch comes back dasrust's, and the same."""
        patch = dasrust.get_example_patch()
        back = pickle.loads(pickle.dumps(patch))
        assert type(back) is dasrust.Patch and type(back.coords) is dasrust.CoordManager
        assert back.equals(patch)


class TestConstruction:
    """Patches and metadata build as dascore builds its own."""

    def test_from_arrays(self):
        """data, coords as arrays, dims."""

        def make(dc):
            data, coords, dims = _arrays(dc)
            return dc.Patch(data=data, coords=coords, dims=dims, attrs={"tag": "x"})

        both(make)

    def test_from_own_coordinates(self):
        """A mapping of each library's own coordinates."""

        def make(dc):
            data, coords, dims = _arrays(dc)
            coords = {
                name: (v[0], dc.core.get_coord(data=v[1]))
                if isinstance(v, tuple)
                else dc.core.get_coord(data=v)
                for name, v in coords.items()
            }
            return dc.Patch(data=data, coords=coords, dims=dims)

        both(make)

    def test_from_manager(self):
        """A manager of the library's own, its dims read from it."""

        def make(dc):
            data, coords, dims = _arrays(dc)
            return dc.Patch(data=data, coords=dc.get_coord_manager(coords, dims))

        both(make)

    def test_from_patch(self):
        """A patch of the library's own."""
        both(lambda dc: dc.Patch(dc.get_example_patch()))

    def test_empty(self):
        """No arguments."""
        both(lambda dc: dc.Patch())

    def test_metadata(self):
        """PatchMeta from a manager and a dtype."""
        both(lambda dc: dc.PatchMeta(coords=dc.get_example_patch().coords, dtype="f4"))

    @pytest.mark.parametrize(
        "make",
        [
            lambda dc: dc.Patch(data=np.zeros(3), coords={"x": range(4)}, dims=("x",)),
            lambda dc: dc.Patch(data=np.zeros(3), coords={"x": range(3)}),
            lambda dc: dc.Patch(np.zeros(3), dims=("x",)),
            lambda dc: dc.PatchMeta(coords={"x": range(3)}, dims=("x",)),
            lambda dc: dc.Patch(dc.get_example_patch().drop_data()),
        ],
    )
    def test_refusals(self, make):
        """What dascore refuses, dasrust refuses alike."""
        both(make)


class TestPrivateDims:
    """A dimension named with an underscore is no private coordinate."""

    @pytest.mark.parametrize("meta", [False, True], ids=["patch", "metadata"])
    def test_drop_private_coords(self, meta):
        """Its private rider goes; the dimension and the data stay."""

        def dropped(dc):
            coords = {"_x": np.arange(3), "y": np.arange(4.0), "_on": ("_x", [1, 2, 3])}
            patch = dc.Patch(data=np.ones((3, 4)), coords=coords, dims=("_x", "y"))
            return (patch.drop_data() if meta else patch).drop_private_coords()

        out = both(dropped).value
        assert out.dims == ("_x", "y")
        assert list(out.coords.coord_map) == ["_x", "y"]
