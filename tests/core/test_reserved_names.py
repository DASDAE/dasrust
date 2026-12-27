"""
The attr names an index reserves for its structural columns, as dascore
1.0.0b1's does (dascore#1809): `base_uri` is an ordinary attr again.
"""

import dascore
import pytest

from boundary import both


def _patches(dc):
    """Two patches abutting along time, of the attr base_uri a and b."""
    whole = dc.get_example_patch("random_das", shape=(4, 200))
    parts = (
        whole.select(time=(0, 100), samples=True),
        whole.select(time=(100, 200), samples=True),
    )
    return [x.update_attrs(base_uri=f"s3://{y}") for x, y in zip(parts, "ab")]


@pytest.fixture
def spooled(tmp_path):
    """A spool of the patches, in memory or of a directory of their files."""
    for k, patch in enumerate(_patches(dascore)):
        dascore.write(patch, tmp_path / f"{k}.h5", "DASDAE")

    def spool(dc, held):
        if held == "memory":
            return dc.spool(_patches(dc))
        return dc.spool(tmp_path).update()

    return spool


@pytest.mark.parametrize("held", ["memory", "directory"])
class TestBaseUri:
    """An attr called base_uri."""

    def test_contents(self, spooled, held):
        """The contents state it as a column."""
        out = both(lambda dc: spooled(dc, held).get_contents())
        assert out.value["base_uri"].tolist() == ["s3://a", "s3://b"]

    def test_select(self, spooled, held):
        """A selection by it keeps its patch."""
        out = both(lambda dc: spooled(dc, held).select(base_uri="s3://a"))
        assert len(out.value) == 1


@pytest.mark.parametrize("name", ["data_id", "origin_id"])
def test_a_dimension_named_as_an_id(tmp_path, name):
    """A chunk along it reads its piece of the file."""
    patch = dascore.get_example_patch(shape=(20, 100)).rename_coords(distance=name)
    dascore.write(patch, tmp_path / "a.h5", "DASDAE")
    out = both(lambda dc: dc.spool(tmp_path).update().chunk(**{name: 5})[1])
    assert out.value.shape == (5, 100)
