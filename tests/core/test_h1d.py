"""
Boundary tests for the last dascore-suite bugs with daso3 in dascore's place
(H1d): each compares daso3 with dascore at the pin.
"""

from decimal import Decimal

import dascore
import numpy as np
import pytest
from dascore.warnings import DASCoreWarning

import daso3
from boundary import both


class TestMessages:
    """What a refused input says, and an input whose id cannot be derived."""

    @pytest.mark.parametrize("given", [1.2, {"a": 1}, np.zeros(3), iter([])])
    def test_spool_of_an_unsupported_type(self, given):
        """A type no spool is built from is refused as dascore refuses it."""
        both(lambda dc: dc.spool(given))

    @pytest.mark.parametrize("kind", [Decimal, float])
    def test_read_bounded_by_an_object_array(self, kind):
        """An object array of positions selects them; Decimals give no id."""
        path = dascore.utils.downloader.fetch("terra15_das_1_trimmed.hdf5")
        values = dascore.read(path)[0].get_array("distance")[:6:2]
        bound = np.array([kind(float(x)) for x in values], dtype=object)

        def read(dc):
            patch = dc.read(path, distance=bound)[0]
            return patch.shape, patch.get_array("distance")

        both(read)

    def test_select_by_an_object_array(self):
        """A patch selects the labels an object array of numbers holds."""
        bound = np.array([Decimal(2), 4.0, Decimal("5.5")], dtype=object)
        both(lambda dc: dc.get_example_patch().select(distance=bound).shape)


class TestBlankConcatenate:
    """Members stating no values along the joined dimension, as dascore joins them."""

    def test_every_member_reduced_warns(self):
        """A join along a dimension every member reduced away warns at plan time."""

        def join(dc):
            spool = dc.get_example_spool()
            reduced = dc.spool([p.mean("time") for p in spool])
            return reduced.concatenate(time=None)[0].get_array("time")

        both(join)

    @pytest.mark.parametrize("kind", ["datetime", "float"])
    def test_blank_member_takes_the_stated_kind(self, kind):
        """A member of no times joins one stating times or numbers as its null."""

        def join(dc):
            patch = dc.get_example_patch()
            size = len(patch.get_array("time"))
            blank = patch.update_coords(time=np.full(size, "NaT", "datetime64[ns]"))
            times = patch.get_array("time")
            values = times if kind == "datetime" else np.arange(size, dtype=float)
            stated = patch.update_coords(time=values)
            return list(dc.spool([blank, stated]).concatenate(time=None))

        both(join)

    @pytest.mark.parametrize("lib", [dascore, daso3])
    def test_warning_names_the_caller(self, lib):
        """The all-missing warning points at the call, not at either library."""
        reduced = lib.spool([p.mean("time") for p in lib.get_example_spool()])
        with pytest.warns(DASCoreWarning, match="dim_reduce") as record:
            reduced.concatenate(time=None)
        assert record[0].filename == __file__

    def test_numbers_respelled_beside_text(self):
        """Metres meet centimetres though text shares the dimension's name."""

        def join(dc):
            first = dc.get_example_patch()
            distance = first.get_coord("distance")
            shifted = first.update_coords(distance_min=distance.max() + distance.step)
            metres = first.rename_coords(distance="range")
            cm = shifted.convert_units(distance="cm").rename_coords(distance="range")
            labels = np.array([f"s{i:03d}" for i in range(len(distance))])
            text = first.update_coords(distance=labels).rename_coords(distance="range")
            out = dc.spool([metres, cm, text]).concatenate(range=None)
            return [x.shape for x in out]

        both(join)

    def test_reduced_members_join_last(self):
        """Members of no values along the dimension follow the stated ones."""

        def join(dc):
            patches = list(dc.get_example_spool(length=3))
            patches += [x.mean("time") for x in patches]
            return dc.spool(patches).concatenate(time=None)

        both(join)


class TestLackingDimension:
    """Members whose envelope along a dimension is missing lack that dimension."""

    @staticmethod
    def _spool(dc, stated=True):
        patches = list(dc.get_example_spool(length=3)) if stated else []
        patches += [x.mean("time") for x in dc.get_example_spool(length=3)]
        return dc.spool(patches)

    @pytest.mark.parametrize("missing", ["raise", "drop"])
    def test_chunk(self, missing):
        """A chunk of reduced members raises, or drops them all."""
        both(lambda dc: self._spool(dc, False).chunk(time=None, on_missing_dim=missing))

    @pytest.mark.parametrize("report", ["get_gaps", "get_coverage"])
    @pytest.mark.parametrize("missing", ["raise", "drop"])
    def test_reports(self, report, missing):
        """Gaps and coverage leave the reduced members out, or refuse them."""
        both(lambda dc: getattr(self._spool(dc), report)(on_missing_dim=missing))


class TestSteplessMerges:
    """Members of no step merge with their data following the merged labels."""

    @staticmethod
    def _member(dc, values, tag):
        labels = np.asarray(values, dtype=float)
        coords = {"distance": [0], "time": labels, "aux": ("time", labels + tag)}
        patch = dc.Patch(
            data=(labels + tag)[None], coords=coords, dims=("distance", "time")
        )
        return patch.set_units(time="s")

    @pytest.mark.parametrize("given", [(0, 1), (1, 0)])
    @pytest.mark.parametrize("sign", [1, -1])
    def test_data_follow_labels(self, given, sign):
        """Data and an associated coordinate follow the merged labels."""
        spans = ([6.0, 5.5, 4.0, 3.0], 0.1), ([2.5, 1.0, 0.0], 0.2)

        def merge(dc):
            members = [self._member(dc, np.multiply(sign, v), t) for v, t in spans]
            spool = dc.spool([members[k] for k in given])
            tolerance = dascore.get_quantity("1 s")
            return spool.chunk(time=None, conflict="drop", tolerance=tolerance)

        both(merge)
