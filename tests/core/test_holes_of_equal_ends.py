"""Coordinates cut to equal ends keep holes of their own in a plan's outputs."""

import numpy as np
import pytest

import dasrust


def _with_a_hole(count):
    """Eight labels from 0 to 13, the first `count` before a hole."""
    runs = ((0.0, count), (6.0 + count, 8 - count))
    coords = [dasrust.get_coord(start=x, step=1.0, shape=(n,)) for x, n in runs]
    return dasrust.core.concat_coords(*coords)


def _patch(x, y0=0, z=4):
    """A patch of holes after `x` and `z` labels, its y from `y0`."""
    coords = {"x": _with_a_hole(x), "y": np.arange(4.0) + y0, "z": _with_a_hole(z)}
    return dasrust.Patch(np.arange(256.0).reshape(8, 4, 8), coords, ("x", "y", "z"))


@pytest.fixture(params=["memory", "files"])
def spool_of(request, tmp_path):
    """Make a spool of patches in memory, or of a file for each."""

    def make(*patches):
        if request.param == "memory":
            return dasrust.spool(list(patches))
        for i, patch in enumerate(patches):
            dasrust.write(patch, tmp_path / f"{i}.h5", "dasdae")
        return dasrust.spool(tmp_path).update()

    return make


def _labels(spool, name):
    """The labels each patch loads."""
    return [patch.get_array(name).tolist() for patch in spool]


class TestHolesOfEqualEnds:
    """A range over the outputs of a plan goes by the holes of each."""

    @pytest.fixture()
    def outputs(self, spool_of):
        """Two patches of other holes in x, cut to equal ends and chunked."""
        spool = spool_of(_patch(4), _patch(6, y0=10))
        return spool.select(x=(1, 13)).chunk(y=4)

    def test_two_patches(self, outputs):
        """Each output starts at its own first label in the range."""
        out = outputs.select(x=(4, 12))
        assert out.get_contents()["x_min"].tolist() == [10.0, 4.0]
        assert _labels(out, "x") == [[10.0, 11.0, 12.0], [4.0, 5.0, 12.0]]

    def test_a_range_in_the_hole_of_one(self, outputs):
        """The other output, which holds a label there, stays."""
        assert _labels(outputs.select(x=(4.5, 5.5)), "x") == [[5.0]]

    def test_two_coordinates_of_a_patch(self, spool_of):
        """The holes of one coordinate are not those of another."""
        out = spool_of(_patch(4, z=6)).select(x=(1, 13), z=(1, 13)).chunk(y=4)
        out = out.select(x=(4, 12), z=(4.5, 5.5))
        assert _labels(out, "x") == [[10.0, 11.0, 12.0]]
        assert _labels(out, "z") == [[5.0]]

    def test_a_plan_of_the_outputs(self, outputs):
        """A chunk and a cut of the outputs in a range lose no patch."""
        out = outputs.select(x=(4.5, 5.5)).chunk(y=2)
        assert _labels(out, "y") == [[10.0, 11.0], [12.0, 13.0]]
        out = out.cut(z=[[0, 2]])
        assert out.get_contents()["x_min"].tolist() == [5.0]
        assert _labels(out, "x") == [[5.0]]
        assert _labels(out, "z") == [[0.0, 1.0, 2.0]]
