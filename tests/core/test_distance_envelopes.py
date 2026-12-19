"""
A spool's distance envelopes as dascore 1.0.0b1 states them: from each
row's coordinate, like any other coordinate's, rather than from a copy the
row keeps (dascore#1809). A snap's restated distance shows in the contents,
text distances join as text, and a sort by distance orders each kind it is
held in among itself.
"""

import dascore
import numpy as np
import pytest

from boundary import both


def _descending(dc):
    """The example patch with its distance turned around, in two halves."""
    patch = dc.get_example_patch().flip("distance")
    return dc.spool(
        [
            patch.select(distance=(0, 150), samples=True),
            patch.select(distance=(150, None), samples=True),
        ]
    )


def _text_halves(dc):
    """The example patch with text distances, in two halves."""
    patch = dc.get_example_patch()
    labels = np.array([f"c{i:03d}" for i in range(patch.coords.coord_size("distance"))])
    patch = patch.update_coords(distance=labels)
    return dc.spool(
        [
            patch.select(distance=(0, 150), samples=True),
            patch.select(distance=(150, None), samples=True),
        ]
    )


class TestSnapped:
    """A snap's restated distance is the one the contents state."""

    @pytest.mark.parametrize("kwargs", [{}, {"reverse": True}, {"step": 2}])
    def test_contents(self, kwargs):
        """The envelopes of each snapped row."""
        both(
            lambda dc: _descending(dc).snap_coords("distance", **kwargs).get_contents()
        )

    def test_chunk_by_feet(self):
        """Windows in feet along a distance a snap turned around."""
        both(
            lambda dc: (
                _descending(dc)
                .snap_coords()
                .chunk(distance=dc.get_quantity("10 ft"), keep_partial=True)
                .get_contents()
            )
        )


class TestText:
    """Text distances are stated and joined as text."""

    def test_contents(self):
        """Each half's first and last label, and no step."""
        both(lambda dc: _text_halves(dc).get_contents())

    def test_concatenated(self):
        """The halves join into one patch."""
        both(lambda dc: list(_text_halves(dc).concatenate(distance=None)))


def _kinds(dc):
    """Patches holding distance as numbers and as times, out of order."""
    patch = dc.get_example_patch()
    labels = np.arange(patch.coords.coord_size("distance"), dtype=float)
    times = [
        patch.update_coords(distance=dc.to_datetime64(labels + x)) for x in (50, 10)
    ]
    numbers = [patch.update_coords(distance=labels + x) for x in (5, 1)]
    out = [times[0], numbers[0], times[1], numbers[1]]
    return [x.update_attrs(tag=str(k)) for k, x in enumerate(out)]


class TestSorted:
    """A sort by distance orders each kind it is held in among itself."""

    @pytest.mark.parametrize("where", ["memory", "directory"])
    def test_kinds(self, tmp_path, where):
        """The numbers, then the times."""
        for k, patch in enumerate(_kinds(dascore)):
            dascore.write(patch, tmp_path / f"{k}.h5", "DASDAE")

        def tags(dc):
            made = dc.spool(_kinds(dc) if where == "memory" else tmp_path)
            return made.sort("distance").get_contents()["tag"].tolist()

        assert both(tags).value == ["3", "1", "2", "0"]
