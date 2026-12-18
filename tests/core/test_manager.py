"""dasrust's coordinate manager: its mappings, its dascore view and conversion."""

import pickle
import subprocess
import sys

import dascore
import numpy as np
import pytest
from dascore.utils._display import render_text

import dasrust
from boundary import Outcome, assert_same, both, run
from core.coord_cases import (
    build_manager,
    manager_case,
    manager_chain,
    run_manager_chain,
)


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
        cm = _example(dasrust)
        assert cm.coord_map is cm.coord_map
        assert cm.coord_map["time"] is cm.coord_map["time"]
        assert cm.dim_map is cm.dim_map

    def test_unchanged_coordinates_carry_over(self):
        """A selection keeps the coordinate objects it does not change."""
        cm = _example(dasrust)
        out, _ = cm.select(time=(None, cm.coord_map["time"].values[10]))
        assert out.coord_map["distance"] is cm.coord_map["distance"]
        assert out.coord_map["lat"] is cm.coord_map["lat"]


class TestView:
    """The manager states dascore's model where dascore reads it."""

    def test_repr(self):
        """The repr is dascore's, from its own display helpers."""
        assert str(_example(dasrust)) == str(_example(dascore))

    def test_repr_section(self):
        """Patch reprs read the manager's section, which renders as dascore's."""
        sections = [_example(dc)._repr_section() for dc in (dascore, dasrust)]
        texts = [[str(render_text(b)) for b in s.body] for s in sections]
        assert texts[0] == texts[1]
        assert str(sections[0].title) == str(sections[1].title)

    def test_unknown_private(self):
        """An unknown underscore name names itself a dascore private."""
        with pytest.raises(AttributeError, match="dascore private `_select_x`"):
            _example(dasrust)._select_x

    @pytest.mark.parametrize("case", range(100))
    def test_pickle(self, case):
        """A pickled manager comes back the same."""
        made = run(build_manager, dasrust, manager_case(case))
        if made.error is not None:
            pytest.skip("this case is refused")
        back = pickle.loads(pickle.dumps(made.value))
        assert type(back) is type(made.value)
        assert_same(made, Outcome(back))


class TestConversion:
    """Managers cross from dascore without changing."""

    @pytest.mark.parametrize("case", range(100))
    def test_from_dascore(self, case):
        """get_coord_manager of a dascore manager is that manager in dasrust."""
        made = run(build_manager, dascore, manager_case(case))
        if made.error is not None:
            pytest.skip("dascore refuses this case")
        both(lambda dc: dc.get_coord_manager(made.value, dims=made.value.dims))


class TestDascorePatch:
    """dascore's own Patch holds a dasrust manager as it is."""

    def test_patch_of_dasrust_manager(self):
        """With dims given, dascore builds the Patch it builds from its own."""

        def made(lib):
            cm = _example(lib)
            return Outcome(
                dascore.Patch(data=np.zeros(cm.shape), coords=cm, dims=cm.dims)
            )

        out = made(dasrust)
        assert_same(made(dascore), out, lambda: made(dascore), provenance=False)
        assert type(out.value.coords) is dasrust.CoordManager


class TestReviewD1c:
    """Manager behaviour the D1c review found differing from dascore."""

    def test_huge_blank_indexes_by_length(self):
        """A 10^12-sample blank is indexed by counting its slice, not listing it."""
        code = (
            "import dasrust; "
            "cm = dasrust.get_coord_manager(dims=('x',), shape=(10**12,));"
            "print(cm.isel(x=slice(None))[0].shape)"
        )
        out = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True
        )
        assert out.returncode == 0 and out.stdout.strip() == "(1000000000000,)"

    def test_limit_moves_the_replacement(self):
        """A limit given beside a replacement moves the replacement."""

        def update(dc):
            cm = dc.get_coord_manager({"x": [0, 1, 2]})
            replacement = dc.core.get_coord(data=[0, 2, 4])
            return cm.update(x=("x", replacement), x_step=1)

        both(update)

    def test_constructor(self):
        """CoordManager(dims=, coord_map=, dim_map=) builds a manager."""

        def make(dc):
            coord_map = {"x": dc.core.get_coord(data=[0, 1])}
            return dc.core.CoordManager(
                dims=("x",), coord_map=coord_map, dim_map={"x": ("x",)}
            )

        both(make)

    def test_negative_shape(self):
        """A negative length for a dimension's blank is refused as dascore does."""
        both(lambda dc: dc.get_coord_manager(dims=("x",), shape=(-1,)))

    def test_empty_attribute(self):
        """An empty attribute name is no private name."""
        both(lambda dc: getattr(dc.get_coord_manager({}), ""))

    def test_steps_before_a_failure_compare(self):
        """A chain that ends in an exception keeps the results before it."""
        case, steps = manager_chain(0)
        out = run_manager_chain(dasrust, case, [*steps, ("decimate", {"nope": 2})])
        assert isinstance(out[-1], AssertionError) and len(out) == len(steps) + 2


class TestCellEdges:
    """Cell edges moved with their labels, as dascore moves them."""

    def test_int_edges_moved_astride_int64(self):
        """Edges whose sums fall both sides of int64's top are float64 in
        numpy, so the moved edges are refused as dascore refuses them.
        """
        big = np.array([2**63 - 20, 2**63 - 15, 2**63 - 8])

        def moved(dc):
            edges = {
                "x_start": ("x", big - 1),
                "x_stop": ("x", big + np.array([4, 5, 7])),
            }
            manager = dc.get_coord_manager({"x": big, **edges}, dims=("x",))
            return manager.update(x=big + 3)

        assert both(moved).error is not None
