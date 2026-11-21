"""daso3's Patch and PatchMeta: their classes, construction and twins."""

import gc
import pickle

import dascore
import numpy as np
import pytest

import daso3
from boundary import both
from daso3.core import _view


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
    """daso3's classes are dascore's, holding daso3's manager."""

    def test_subclasses(self):
        """Patch and PatchMeta subclass dascore's, so its checks pass."""
        patch = daso3.get_example_patch()
        assert isinstance(patch, dascore.Patch) and isinstance(patch, daso3.Patch)
        assert isinstance(patch.drop_data(), dascore.PatchMeta)

    def test_holds_daso3_manager_and_dascore_attrs(self):
        """The manager and coordinates are daso3's; the attrs are dascore's."""
        patch = daso3.get_example_patch()
        assert type(patch.coords) is daso3.CoordManager
        assert type(patch.get_coord("time")) is daso3.NumericCoord
        assert type(patch.attrs) is dascore.PatchAttrs

    def test_metadata_round_trip(self):
        """drop_data gives daso3 metadata, and to_patch gives a daso3 patch back."""
        patch = daso3.get_example_patch()
        meta = patch.drop_data()
        assert type(meta) is daso3.PatchMeta
        assert type(meta.coords) is daso3.CoordManager
        assert type(meta.to_patch(patch.data)) is daso3.Patch

    def test_bare_metadata_makes_daso3_patches(self):
        """Metadata built directly makes daso3 patches."""
        patch = daso3.get_example_patch()
        meta = daso3.PatchMeta(coords=patch.coords, dtype=patch.dtype)
        assert type(meta.to_patch(patch.data)) is daso3.Patch

    def test_processing_keeps_the_class(self):
        """A processor run on a daso3 patch gives back a daso3 patch."""
        out = daso3.get_example_patch().pass_filter(time=(None, 10))
        assert type(out) is daso3.Patch and type(out.coords) is daso3.CoordManager

    def test_subclass_stays_a_subclass(self):
        """A subclass of daso3's Patch comes back that subclass from processing."""

        class Mine(daso3.Patch):
            pass

        mine = Mine(daso3.get_example_patch())
        assert type(mine.transpose()) is Mine
        assert type(mine.drop_data().to_patch(mine.data)) is Mine

    def test_pickle(self):
        """A pickled patch comes back daso3's, and the same."""
        patch = daso3.get_example_patch()
        back = pickle.loads(pickle.dumps(patch))
        assert type(back) is daso3.Patch and type(back.coords) is daso3.CoordManager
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
        """What dascore refuses, daso3 refuses alike."""
        both(make)


class TestTwins:
    """A daso3 object's dascore twin is built once and leads back to it."""

    def test_built_once(self):
        """The twin of a coordinate and of a manager is the same object each time."""
        cm = daso3.get_example_patch().coords
        coord = cm.coord_map["time"]
        assert _view.twin(coord) is _view.twin(coord)
        assert _view.manager_twin(cm) is _view.manager_twin(cm)

    def test_origin(self):
        """A twin leads back to the engine object it was built for."""
        cm = daso3.get_example_patch().coords
        assert _view.origin(_view.manager_twin(cm)) is cm._e
        assert _view.origin(_view.twin(cm.coord_map["time"])) is cm.coord_map["time"]._e

    def test_copy_is_no_twin(self):
        """A copy dascore makes of a twin is converted, not taken for the twin."""
        coord = daso3.get_example_patch().get_coord("time")
        copied = _view.twin(coord).model_copy()
        assert _view.origin(copied) is None
        assert _view.from_dascore(copied) == coord

    def test_released(self):
        """A twin's trace goes when its engine object does."""
        coord = daso3.core.get_coord(start=0, stop=10, step=1)
        key = id(_view.twin(coord))
        assert key in _view._ORIGINS
        del coord
        gc.collect()
        assert key not in _view._ORIGINS
