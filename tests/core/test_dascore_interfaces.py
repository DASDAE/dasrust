"""
dasrust's classes at dascore's interfaces (P5): registered, they pass the
checks dascore makes of objects it did not build, and the builders on each
side rebuild the other's coordinates as their own.
"""

import dascore
import numpy as np
import pytest
from dascore import extensions as interfaces

import dasrust
from boundary import both


class _StandIn:
    """Another package's object, answering as the one it holds."""

    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def __len__(self):
        return len(self._inner)


@interfaces.BaseNumericCoord.register
class _NumericCoord(_StandIn):
    """Another package's numeric coordinate."""


@interfaces.BaseStringCoord.register
class _StringCoord(_StandIn):
    """Another package's text coordinate."""


class _Bare(_NumericCoord):
    """A numeric stand-in with no `unit_str`, which the interface does not state."""

    def __getattr__(self, name):
        if name == "unit_str":
            raise AttributeError(name)
        return super().__getattr__(name)


@interfaces.BaseCoordManager.register
class _Manager(_StandIn):
    """Another package's coordinate manager."""


@interfaces.BaseSpool.register
class _Spool(_StandIn):
    """Another package's spool."""


def _coords(dc):
    """A range, labels with a gap, and text, built by dc."""
    gapped = dc.core.concat_coords(
        dc.get_coord(start=0.0, stop=3.0, step=1.0, units="m"),
        dc.get_coord(data=np.array([7.0, 8.5]), units="m"),
    )
    return {
        "range": dc.get_coord(start=0, stop=10, step=1, units="s"),
        "gapped": gapped,
        "text": dc.get_coord(data=np.array(["a", "b"])),
    }


@pytest.fixture(scope="module")
def objects(tmp_path_factory):
    """One of each kind of dasrust object, by the interface it registers with."""
    patch = dasrust.get_example_patch()
    path = tmp_path_factory.mktemp("lazy") / "patch.h5"
    patch.io.write(path, "DASDAE")
    lazy = dasrust.spool(path)[0].set_backend("lazy")
    coords = _coords(dasrust)
    return {
        interfaces.BaseNumericCoord: coords["range"],
        interfaces.BaseStringCoord: coords["text"],
        interfaces.BaseCoordManager: patch.coords,
        interfaces.BaseLazyArray: lazy._data,
        interfaces.BaseSpool: dasrust.spool(patch),
    }


# each interface, with dascore's concrete class of it
CONCRETE = {
    interfaces.BaseNumericCoord: dascore.core.coords.NumericCoord,
    interfaces.BaseStringCoord: dascore.core.coords.CoordString,
    interfaces.BaseCoordManager: dascore.CoordManager,
    interfaces.BaseLazyArray: interfaces.LazyArray,
    interfaces.BaseSpool: dascore.Spool,
}


class TestRegistered:
    """Each dasrust object is an instance of its interface, with its members."""

    @pytest.mark.parametrize("interface", CONCRETE, ids=lambda x: x.__name__)
    def test_instance(self, objects, interface):
        """The interface accepts the object; dascore's concrete class does not."""
        assert isinstance(objects[interface], interface)
        assert not isinstance(objects[interface], CONCRETE[interface])

    @pytest.mark.parametrize("interface", CONCRETE, ids=lambda x: x.__name__)
    def test_members(self, objects, interface):
        """Every member the interface states is the object's."""
        stated = set(interface.__abstractmethods__)
        for klass in interface.__mro__:
            stated |= set(getattr(klass, "__annotations__", {}))
        assert not sorted(x for x in stated if not hasattr(objects[interface], x))

    def test_kinds_apart(self, objects):
        """A numeric coordinate is not text, nor text numeric."""
        assert not isinstance(
            objects[interfaces.BaseNumericCoord], interfaces.BaseStringCoord
        )
        assert not isinstance(
            objects[interfaces.BaseStringCoord], interfaces.BaseNumericCoord
        )


class TestRebuilt:
    """A builder rebuilds another library's coordinate as its own, same id."""

    @pytest.mark.parametrize("name", ["range", "gapped", "text"])
    def test_get_coord(self, name):
        """get_coord(data=...) of the other library's coordinate."""

        def rebuilt(dc):
            other = dasrust if dc is dascore else dascore
            coord = _coords(other)[name]
            out = dc.get_coord(data=coord)
            return out, out.data_id == coord.data_id

        both(rebuilt)

    @pytest.mark.parametrize("name", ["range", "gapped", "text"])
    def test_get_coord_manager(self, name):
        """A manager built of the other library's coordinate holds its own."""

        def rebuilt(dc):
            other = dasrust if dc is dascore else dascore
            coord = _coords(other)[name]
            return dc.get_coord_manager({"x": coord}, dims=("x",))

        both(rebuilt)

    @pytest.mark.parametrize("name", ["range", "gapped", "text"])
    def test_another_package(self, name):
        """Another package's registered coordinate, from its model_dump."""

        def rebuilt(dc):
            coord = _coords(dc)[name]
            kind = _StringCoord if name == "text" else _NumericCoord
            given = kind(coord)
            built = dc.get_coord(data=given)
            held = dc.get_coord_manager({"x": given}, dims=("x",))
            return built, held, built.data_id == coord.data_id

        both(rebuilt)

    def test_compared_and_aligned(self):
        """approx_equal and align_to read a stand-in by the interface alone."""

        def compared(dc):
            coord = dc.get_coord(start=0, stop=10, step=1, units="m")
            other = _Bare(dc.get_coord(start=2, stop=12, step=1, units="m"))
            return coord.approx_equal(other), coord.align_to(other)

        both(compared)

    @pytest.mark.parametrize("theirs", [False, True], ids=["other library", "stand-in"])
    def test_concat_coords(self, theirs):
        """concat_coords joins the other library's or a stand-in's pieces."""

        def joined(dc):
            other = dasrust if dc is dascore else dascore
            pieces = _coords(dc if theirs else other)["gapped"].segments
            given = [_NumericCoord(x) for x in pieces] if theirs else pieces
            return dc.core.concat_coords(*given)

        both(joined)


class TestManagerEquality:
    """A manager equals another library's, or a stand-in, holding the same."""

    def test_other_library(self):
        """Equal coordinates are equal managers, whichever library holds them."""

        def compared(dc):
            other = dasrust if dc is dascore else dascore
            mine = dc.get_example_patch().coords
            theirs = other.get_example_patch().coords
            renamed = theirs.rename_coord(time="t")
            return mine.equals(theirs), mine == theirs, mine.equals(renamed)

        both(compared)

    def test_stand_in(self):
        """A stand-in manager compares, and builds a dasrust manager."""
        coords = dascore.get_example_patch().coords
        mine = dasrust.get_example_patch().coords
        assert mine.equals(_Manager(coords))
        built = dasrust.get_coord_manager(_Manager(coords))
        assert type(built) is dasrust.CoordManager and built == mine


# Labels stored wider than they are, in other dtypes, and none.
STORED_TEXT = {
    "wider": np.array(["a", "bc"], "<U9"),
    "byte_swapped": np.array(["a", "bc"], ">U2"),
    "bytes": np.array([b"a", b"bc"], "S4"),
    "objects": np.array(["a", "bc"], object),
    "cut": np.array(["a", "bc", "longer"])[:2],
    "blank": np.array(["", "a"], "<U3"),
    "none": np.array([], "<U5"),
}


class TestStringConstruction:
    """CoordString builds and validates as dascore's model does."""

    @pytest.mark.parametrize(
        "values", [np.array(["a", "b"]), np.array([b"a", b"b"]), np.array([1, 2])]
    )
    def test_values(self, values):
        """Texts and bytes build one; numbers are refused as pydantic refuses."""
        both(lambda dc: dc.core.coords.CoordString(values=values))

    @pytest.mark.parametrize("stored", STORED_TEXT)
    def test_labels_are_as_wide_as_the_longest(self, stored):
        """Equal labels are one coordinate, of one dtype and data id, however
        they were stored, and so are those a selection leaves.
        """
        values = STORED_TEXT[stored]

        def made(dc):
            coord = dc.get_coord(data=values)
            assert coord == dc.get_coord(data=values.tolist() or np.array([], "U1"))
            kept = [coord[:1], coord.select("a")[0], coord.select("b*")[0]]
            shown = [coord, *kept, coord.sort()[0], coord.reduce_coord("empty")]
            return [(x, x.dtype.str, x.data_id) for x in shown]

        both(made)

    def test_text_of_two_widths_merges(self):
        """Patches whose codes were stored at two widths join as one."""

        def merged(dc):
            patches = []
            for k, dtype in enumerate(["<U1", "<U4", "S2"]):
                codes = ("distance", np.array(["a", "b"], dtype))
                coords = {
                    "time": np.arange(3) + 3 * k,
                    "distance": [0, 1],
                    "sta": codes,
                }
                dims = ("distance", "time")
                patches.append(dc.Patch(np.ones((2, 3)) * k, coords=coords, dims=dims))
            return list(dc.spool(patches).chunk(time=None))

        assert len(both(merged).value) == 1

    @pytest.mark.parametrize("given", ["dump", "array"])
    def test_model_validate(self, given):
        """A dump validates to a coordinate; an array is refused."""

        def validated(dc):
            coord = dc.get_coord(data=np.array(["a", "b"]))
            obj = coord.model_dump() if given == "dump" else np.array(["a"])
            return dc.core.coords.CoordString.model_validate(obj)

        both(validated)


class TestSpoolDispatch:
    """dc.spool hands another package's spool back as it is."""

    def test_stand_in(self):
        """A registered spool is returned unchanged by either library."""

        def handed(dc):
            spool = _Spool(dc.spool(dc.get_example_patch()))
            return dc.spool(spool) is spool

        both(handed)
