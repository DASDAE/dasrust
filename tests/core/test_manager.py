"""daso3's coordinate manager: its mappings, its dascore view and conversion."""

import pickle

import dascore
import numpy as np
import pytest
from dascore.utils.display import render_text

import daso3
from boundary import Outcome, assert_same, both, run
from core.coord_cases import build_manager, manager_case


def _example(dc):
    patch = dascore.get_example_patch()
    coords = {
        "time": patch.coords.get_array("time"),
        "distance": patch.coords.get_array("distance"),
        "lat": ("distance", np.linspace(0, 1, 300)),
        "_hidden": ("time", np.arange(2000)),
    }
    return dc.get_coord_manager(coords, dims=("distance", "time"))


class TestMaps:
    """coord_map and dim_map are made once."""

    def test_coord_map_is_one_mapping(self):
        """Repeated access gives the same coordinate object."""
        cm = _example(daso3)
        assert cm.coord_map is cm.coord_map
        assert cm.coord_map["time"] is cm.coord_map["time"]
        assert cm.dim_map is cm.dim_map

    def test_unchanged_coordinates_carry_over(self):
        """A selection keeps the coordinate objects it does not change."""
        cm = _example(daso3)
        out, _ = cm.select(time=(None, cm.coord_map["time"].values[10]))
        assert out.coord_map["distance"] is cm.coord_map["distance"]
        assert out.coord_map["lat"] is cm.coord_map["lat"]


class TestView:
    """The manager states dascore's model where dascore reads it."""

    def test_repr(self):
        """The repr is dascore's, from its own display helpers."""
        assert str(_example(daso3)) == str(_example(dascore))

    def test_repr_section(self):
        """Patch reprs read the manager's section, which renders as dascore's."""
        sections = [_example(dc)._repr_section() for dc in (dascore, daso3)]
        texts = [[str(render_text(b)) for b in s.body] for s in sections]
        assert texts[0] == texts[1]
        assert str(sections[0].title) == str(sections[1].title)

    def test_unknown_private(self):
        """An unknown underscore name names itself a dascore private."""
        with pytest.raises(AttributeError, match="dascore private `_select_x`"):
            _example(daso3)._select_x

    @pytest.mark.parametrize("case", range(100))
    def test_pickle(self, case):
        """A pickled manager comes back the same."""
        made = run(build_manager, daso3, manager_case(case))
        if made.error is not None:
            pytest.skip("this case is refused")
        back = pickle.loads(pickle.dumps(made.value))
        assert type(back) is type(made.value)
        assert_same(made, Outcome(back))


class TestConversion:
    """Managers cross from dascore without changing."""

    @pytest.mark.parametrize("case", range(100))
    def test_from_dascore(self, case):
        """get_coord_manager of a dascore manager is that manager in daso3."""
        made = run(build_manager, dascore, manager_case(case))
        if made.error is not None:
            pytest.skip("dascore refuses this case")
        both(lambda dc: dc.get_coord_manager(made.value, dims=made.value.dims))


class TestDascorePatch:
    """dascore's own Patch takes a daso3 manager through its conversion."""

    def test_patch_of_daso3_manager(self):
        """With dims given, dascore builds the Patch it builds from its own."""

        def made(lib):
            cm = _example(lib)
            return Outcome(
                dascore.Patch(data=np.zeros(cm.shape), coords=cm, dims=cm.dims)
            )

        out = made(daso3)
        assert_same(made(dascore), out, lambda: made(dascore), provenance=False)
        assert isinstance(out.value.coords, dascore.core.CoordManager)
