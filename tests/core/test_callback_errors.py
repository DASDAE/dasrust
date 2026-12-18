"""Findings of the R reviews, kept as regressions."""

from unittest.mock import patch

import numpy as np
import pytest
from dascore.core.coords import concat_coords as dascore_concat
from dascore.extensions import GapTolerance

import dasrust
from boundary import both


def _labels(dc):
    """Unevenly spaced labels: one run read from a window of its store."""
    return dc.get_coord(data=np.array([1.0, 3.0, 7.0, 8.0, 20.0]))[1:4]


def _runs(dc):
    """A grid run, then a labels run."""
    concat = dasrust.concat_coords if dc is dasrust else dascore_concat
    first = dc.get_coord(start=-10.0, stop=-7.0, step=1.0)
    return concat(first, dc.get_coord(data=np.array([1.0, 3.0, 7.0])))


class TestIndexValues:
    """`_get_index_values` reads only the coordinate's own labels."""

    @pytest.mark.parametrize("make", [_labels, _runs])
    @pytest.mark.parametrize("indices", [[0, -1], [2], [5], [6], [-7], [2, 9]])
    def test_as_numpy_indexes(self, make, indices):
        """In range a label, past the labels numpy's IndexError."""
        both(lambda dc: make(dc)._get_index_values(np.asarray(indices)))


class _Unprintable(float):
    """A chunk length whose text cannot be made."""

    def __str__(self):
        raise LookupError("no text")


def _refuse(*args, **kwargs):
    raise RuntimeError("the callback refused")


class TestCallbackErrors:
    """A callback's exception reaches the caller as it was raised."""

    def test_before_the_request_is_read_again(self):
        """A tolerance that raises is raised, not the length's text failing."""

        def chunk(dc):
            spool = dc.spool([dc.get_example_patch()])
            with patch.object(GapTolerance, "resolve", _refuse):
                return spool.chunk(distance=_Unprintable(10), tolerance=1)

        both(chunk)

    def test_a_swallowed_callback_error_stays_swallowed(self):
        """A partition's unit refusal the plan passes over leaves the conflict."""

        def chunk(dc):
            patches = [
                dc.Patch(
                    data=np.arange(5.0),
                    coords={"x": np.arange(start, start + 5.0)},
                    dims=("x",),
                )
                .set_units(x=unit)
                .update_attrs(tag=tag)
                for start, unit, tag in [(0, "m", "a"), (5, "m", "b"), (20, "s", "c")]
            ]
            return dc.spool(patches).chunk(x=dc.get_quantity("3 m"), group=())

        both(chunk)
