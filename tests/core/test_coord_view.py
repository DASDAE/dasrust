"""The dascore view of dasrust coordinates, and conversion between the two."""

import pickle

import dascore
import numpy as np
import pytest

import dasrust
from boundary import Outcome, assert_same, both, run
from core.coord_cases import build, construction


def _built(case, runs=False):
    """A seed's coordinate from both libraries; with runs, a numeric one."""
    spec = construction(case)
    made = run(build, dascore, spec)
    if made.error is not None:
        pytest.skip("dascore refuses this case")
    if runs and not hasattr(made.value, "runs"):
        pytest.skip("string coordinates have no runs")
    return made.value, build(dasrust, spec)


class TestView:
    """dasrust coordinates state dascore's model."""

    @pytest.mark.parametrize("case", range(300))
    def test_dump(self, case):
        """model_dump matches dascore's, field for field."""
        expected, actual = _built(case)
        assert_same(run(expected.model_dump), run(actual.model_dump))
        kwargs = {"exclude_defaults": True}
        assert_same(
            run(expected.model_dump, **kwargs), run(actual.model_dump, **kwargs)
        )

    @pytest.mark.parametrize("case", range(300))
    def test_runs_and_identity(self, case):
        """Runs, grid, partial flag and identity are dascore's."""
        expected, actual = _built(case, runs=True)
        assert expected.runs == actual.runs
        assert expected._grid == actual._grid
        assert expected._partial == actual._partial
        assert expected._identity() == actual._identity()
        assert_same(Outcome(dict(expected.sources)), Outcome(dict(actual.sources)))

    @pytest.mark.parametrize("case", range(300))
    def test_with_runs(self, case):
        """_with_runs of a coordinate's own runs rebuilds it."""
        expected, actual = _built(case, runs=True)
        assert_same(
            run(expected._with_runs, expected.runs), run(actual._with_runs, actual.runs)
        )

    @pytest.mark.parametrize("case", range(300))
    def test_pickle(self, case):
        """A pickled coordinate comes back the same."""
        _, actual = _built(case)
        back = pickle.loads(pickle.dumps(actual))
        assert type(back) is type(actual)
        assert_same(Outcome(actual), Outcome(back))


class TestRunFields:
    """Runs are built by keyword, against field names checked at import."""

    def test_fields_match(self):
        """The run fields of dascore are those the engine states."""
        dasrust._engine.check_fields()

    def test_other_fields_refused(self):
        """A run dascore gave other fields to is refused, not mislabelled."""
        fields = {**dasrust._engine.run_fields(), "blank": ("start", "shape", "stop")}
        with pytest.raises(ImportError, match="Blank has fields"):
            dasrust._engine.check_fields(fields)


class TestConversion:
    """Coordinates cross between the libraries without changing."""

    @pytest.mark.parametrize("case", range(300))
    def test_from_dascore(self, case):
        """get_coord(data=dascore_coord) is that coordinate in dasrust."""
        expected, _ = _built(case)
        both(lambda dc: dc.core.get_coord(data=expected))

    @pytest.mark.parametrize("case", range(300))
    def test_to_dascore(self, case):
        """Dascore's get_coord_manager reads a dasrust coordinate as its own."""
        expected, actual = _built(case)
        if len(expected.shape) != 1:
            pytest.skip("a dimension is 1-D")
        want = run(dascore.get_coord_manager, {"x": expected}, dims=("x",))
        made = run(dascore.get_coord_manager, {"x": actual}, dims=("x",))
        assert_same(want, made, provenance=False)

    def test_copies_labels(self):
        """A converted coordinate copies dascore's stored array, which
        dascore's own references could make writable again.
        """
        coord = dascore.core.get_coord(data=np.array([3.0, 1.0, 2.0]))
        out = dasrust.core.get_coord(data=coord)
        (array,) = coord.sources.values()
        assert not np.shares_memory(out.values, array)


class TestDascorePatch:
    """dascore's own Patch takes dasrust coordinates through its conversion."""

    def test_patch_of_dasrust_coords(self):
        """Dascore builds the same Patch from dasrust coordinates as from its own."""
        time = np.datetime64("2020-01-01") + np.arange(10) * np.timedelta64(1, "ms")
        distance = np.arange(5) * 1.5

        def made(lib):
            coords = {
                "distance": lib.core.get_coord(data=distance, units="m"),
                "time": lib.core.get_coord(data=time),
            }
            dims = ("distance", "time")
            return Outcome(
                dascore.Patch(data=np.zeros((5, 10)), coords=coords, dims=dims)
            )

        out = made(dasrust)
        assert_same(made(dascore), out, lambda: made(dascore), provenance=False)
        coords = out.value.coords
        assert isinstance(coords.coord_map["time"], dascore.core.coords.NumericCoord)


class TestPastInt64:
    """uint64 labels past an int64, which dascore's grids cannot compute."""

    @pytest.mark.parametrize(
        "labels", [[2**63 + 2, 2**63 + 4, 2**63 + 6], [2**63 - 2, 2**63 - 1, 2**63]]
    )
    def test_printed_as_dascores(self, labels):
        """The coordinate, its manager and a patch print as dascore's."""
        labels = np.array(labels, dtype="uint64")

        def printed(dc):
            patch = dc.Patch(data=np.ones(3), coords={"x": labels}, dims=("x",))
            coord = patch.get_coord("x")
            return repr(coord), str(coord), repr(patch.coords), str(patch)

        both(printed)
