"""
The parity review's findings (`.scratch/review-astra-2/parity.md`, R3a),
each a case that failed before its fix.
"""

import numpy as np
import pytest

from boundary import both
from test_spectral_analyses import numpys

# float32 samples whose transforms rustfft overflows where scipy's do not
NEAR_THE_TOP = np.array([[1, -1, -1, -1, -1]], dtype="float32") * np.float32(1e38)


class TestDescendingWithUnsigned:
    """Unsigned selectors negate as floats, as dascore negates them, on
    descending signed labels.
    """

    @pytest.mark.parametrize("dtype", ["uint8", "uint16", "uint32", "uint64"])
    def test_order(self, dtype):
        """Ordering by unsigned labels keeps every one asked for."""

        def order(dc):
            patch = dc.Patch(
                data=np.array([20, 10, 0]), coords={"x": [2, 1, 0]}, dims=("x",)
            )
            return patch.order(x=np.array([1, 0, 1], dtype=dtype))

        both(order)

    def test_order_at_the_least(self):
        """A falling coordinate that ends on its dtype's least value keeps
        every label asked for.
        """

        def order(dc):
            labels = np.array([-1, -5, -128], dtype="int8")
            patch = dc.Patch(data=np.arange(3), coords={"x": labels}, dims=("x",))
            return patch.order(x=labels[[2, 0]])

        both(order)


class TestTransformsPastTheFloat:
    """A transform the engine overflows is numpy's."""

    @pytest.mark.parametrize(
        "call",
        [
            lambda p: p.dft("time", pad=False),
            lambda p: p.hilbert("time"),
            lambda p: p.envelope("time"),
            lambda p: p.dft("time", pad=False).idft(),
        ],
        ids=["dft", "hilbert", "envelope", "idft"],
    )
    def test_numpys(self, call):
        """The transform declines to numpy, whose values stay finite."""
        numpys(call, NEAR_THE_TOP)


class TestScalarCoordinates:
    """A 0-d coordinate's reduction and update reach no length."""

    def test_reduce(self):
        """A 0-d coordinate reduces to one label."""
        both(lambda dc: dc.get_coord(data=np.array(5)).reduce_coord("mean"))

    def test_update(self):
        """A 0-d coordinate takes new values."""
        both(lambda dc: dc.get_coord(data=np.array(5)).update(values=np.array([6])))


class TestNegativeDecimation:
    """An unfiltered decimation by a negative factor is numpy's reversed
    stride.
    """

    def test_numpys(self):
        """The decimation declines to numpy, which reverses the samples."""
        numpys(lambda p: p.decimate(time=-1, filter_type=None), np.arange(8.0)[None])


class TestTextDimension:
    """Planning along text labels is refused, rather than reading them as
    missing.
    """

    @staticmethod
    def _spool(dc):
        patch = dc.Patch(data=np.arange(3), coords={"x": ["a", "b", "c"]}, dims=("x",))
        return dc.spool([patch])

    @pytest.mark.parametrize("missing", ["raise", "drop"])
    def test_chunk(self, missing):
        """Chunking refuses text labels whatever `on_missing_dim` says."""
        both(lambda dc: self._spool(dc).chunk(x=None, on_missing_dim=missing))

    def test_chunk_plan(self):
        """A chunk plan refuses them too."""
        both(lambda dc: self._spool(dc).chunk_plan(x=None))

    def test_fill_gaps(self):
        """So does a fill."""
        both(lambda dc: len(self._spool(dc).fill_gaps("x")))

    @pytest.mark.parametrize("report", ["get_gaps", "get_coverage"])
    def test_reports(self, report):
        """Text has no distances for a report to measure."""
        found = both(lambda dc: getattr(self._spool(dc), report)("x"))
        assert "but the dimension 'x' holds text" in str(found.error)

    @pytest.mark.parametrize(
        "run",
        [
            lambda spool: spool.get_gaps("x"),
            lambda spool: spool.get_coverage("x"),
            lambda spool: spool.cut(x=[[1, 6]]).get_contents(),
        ],
    )
    def test_text_beside_the_dimension(self, run):
        """A patch without the dimension may hold text under its name."""

        def reported(dc):
            text = {"y": np.arange(3), "x": ("y", ["A", "B", "C"])}
            spool = dc.spool(
                [
                    dc.Patch(np.arange(3), coords={"x": np.arange(3)}, dims=("x",)),
                    dc.Patch(np.arange(3), coords=text, dims=("y",)),
                    dc.Patch(np.arange(3), coords={"x": np.arange(5, 8)}, dims=("x",)),
                ]
            )
            return run(spool)

        assert both(reported).error is None

    @pytest.mark.parametrize("first", ["text", "numbers"])
    def test_text_among_other_labels(self, first):
        """Text among number or time labels is dascore's ValueError, its
        frame casting the text to float.
        """

        def chunk(dc):
            labels = {"text": ["q", "r"], "numbers": [5.0, 6.0]}
            order = [first, *(k for k in labels if k != first)]
            made = [
                dc.Patch(data=np.arange(2), coords={"x": labels[k]}, dims=("x",))
                for k in order
            ]
            times = np.datetime64("2020-01-01") + np.arange(2) * np.timedelta64(1, "s")
            made.append(dc.Patch(data=np.arange(2), coords={"x": times}, dims=("x",)))
            return dc.spool(made).chunk(x=None)

        both(chunk)


class TestUnknownUnits:
    """Units of a coordinate the manager lacks raise KeyError."""

    @pytest.mark.parametrize("method", ["convert_units", "set_units"])
    def test_key_error(self, method):
        """The missing name is the KeyError dascore's map raises."""

        def change(dc):
            patch = dc.get_example_patch("random_das", shape=(1, 3))
            return getattr(patch, method)(missing="m")

        both(change)
