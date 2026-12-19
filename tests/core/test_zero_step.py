"""
A one-sample coordinate whose step is zero keeps it through a merge, as
dascore 1.0.0b1's planned rows keep it (dascore#1809).
"""

import dascore
import pytest

from boundary import both


def _patches(dc, name):
    """Two patches abutting along time, `name` one sample of step zero."""
    patch = dc.get_example_patch().select(distance=(0, 1), samples=True)
    patch = patch.rename_coords(distance=name)
    patch = patch.update_coords(**{name: dc.get_coord(data=[1.5], step=0)})
    time = patch.get_coord("time")
    return [patch, patch.update_coords(time_min=time.max() + time.step)]


@pytest.mark.parametrize("name", ["distance", "y"])
@pytest.mark.parametrize("method", ["chunk", "concatenate"])
@pytest.mark.parametrize("held", ["memory", "directory"])
def test_merged_step_stated(tmp_path, name, method, held):
    """The merged row states the zero step its patches hold."""
    for k, patch in enumerate(_patches(dascore, name)):
        dascore.write(patch, tmp_path / f"{k}.h5", "DASDAE")

    def merged(dc):
        given = _patches(dc, name) if held == "memory" else tmp_path
        spool = dc.spool(given)
        if held == "directory":
            spool = spool.update()
        out = getattr(spool, method)(time=None)
        return out.get_contents(), out[0].get_coord(name).step

    contents, step = both(merged).value
    assert contents[f"{name}_step"].tolist() == [0.0]
    assert step == 0
