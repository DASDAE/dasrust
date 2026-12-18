"""Coordinate findings of the area reviews, kept as regressions."""

import numpy as np
import pytest
from pydantic_core import ValidationError

import dasrust
from boundary import both

# A float's mantissa shifted past what an i128 holds.
WIDE = float.fromhex("0x1.fffffffffffffp+132")


class TestTimeUnits:
    """Months and years compare in the unit numpy computes them in."""

    @pytest.mark.parametrize("kind", ["datetime64", "timedelta64"])
    def test_coarser_labels_select_on_their_own(self, kind):
        """Two-month labels and a one-month bound: February holds no label."""

        def select(dc):
            data = np.array([0, 2, 1], dtype=f"{kind}[2M]")
            bound = np.array(1, dtype=f"{kind}[M]")[()]
            return dc.get_coord(data=data).select((bound, bound))

        both(select)


class TestObjectReductions:
    """An object coordinate's extremes and order are numpy's, as dascore's are."""

    LABELS = (
        [3, 1, 2],
        [1, 2, 3],
        [3.0, 2.0, 1.0],
        [1.5, float("nan"), 0.5],
        [1, "a", None],
        [None, 2, 1],
        ["b", "a"],
        [5],
    )

    @pytest.mark.parametrize("labels", LABELS)
    def test_reductions(self, labels):
        """min, max, sorted and reverse_sorted, or numpy's TypeError."""

        def reduced(dc):
            coord = dc.get_coord(data=np.array(labels, dtype=object))
            out = []
            for name in ("min", "max", "sorted", "reverse_sorted"):
                try:
                    value = getattr(coord, name)
                    out.append(value() if callable(value) else value)
                except TypeError as error:
                    out.append(type(error))
            return out

        both(reduced)

    def test_two_dimensions(self):
        """Labels on two dimensions reduce over every label."""
        labels = np.array([[3, 1], [2, 5]], dtype=object)
        assert both(lambda dc: dc.get_coord(data=labels).min()).value == 1

    def test_float16_still_refused(self):
        """Other values-only dtypes keep their refusal (a deviation)."""
        coord = dasrust.get_coord(data=np.array([2.0, 1.0], dtype=np.float16))
        with pytest.raises(NotImplementedError, match="float16"):
            coord.min()


class TestTextOther:
    """A numeric coordinate compares with a text one as dascore's do."""

    def test_blank_aligns_to_text(self):
        """A blank broadcasts against text labels of its length."""
        both(
            lambda dc: dc.get_coord(shape=(2,)).align_to(dc.get_coord(data=["a", "b"]))
        )

    def test_numbers_align_to_text(self):
        """Numbers and text share no label: both come back empty."""
        both(
            lambda dc: dc.get_coord(data=[0, 1]).align_to(dc.get_coord(data=["a", "b"]))
        )

    @pytest.mark.parametrize("text", [[], ["a"], ["a", "b", "c", "d"]])
    def test_order_by_text(self, text):
        """Text orders a numeric coordinate by nothing, or is refused."""
        array = np.array(text, dtype="<U1")
        both(lambda dc: dc.get_coord(data=[0, 1]).order(array))

    def test_approx_equal_to_text(self):
        """Different shapes are not approximately equal."""
        both(
            lambda dc: dc.get_coord(data=[0, 1]).approx_equal(dc.get_coord(data=["a"]))
        )


class TestLargeBlank:
    """A blank aligns without reading labels it has none of."""

    def test_aligns_to_itself(self):
        """A blank of 2**61 samples aligns to itself unchanged."""

        def align(dc):
            coord = dc.get_coord(shape=(2**61,))
            one, two, first, second = coord.align_to(coord)
            return one is coord, two is coord, first, second

        both(align)


class TestRefusedNotWrapped:
    """Arithmetic past a machine word refuses instead of wrapping."""

    def test_grid_end_past_an_i128(self):
        """A grid whose last label passes an i128 is refused, not wrapped."""
        # dascore's message names the object dtype numpy gives such an int
        with pytest.raises(ValidationError, match="exceeds the int64 range"):
            dasrust.get_coord(start=0, step=1 << 126, shape=(5,))

    @pytest.mark.parametrize("length", [1 << 64, (1 << 64) + 5])
    def test_change_length_past_an_index(self, length):
        """A length no index holds is refused (a deviation)."""
        with pytest.raises(OverflowError, match="index-sized"):
            dasrust.get_coord(shape=(5,)).change_length(length)

    @pytest.mark.parametrize("enforce", [False, True])
    @pytest.mark.parametrize("start", [0, 0.0])
    def test_sample_count_past_an_i128(self, enforce, start):
        """A count an i128 cannot hold is refused (a deviation)."""
        coord = dasrust.get_coord(start=start, step=1, shape=(2,))
        with pytest.raises(OverflowError):
            coord.get_sample_count(WIDE, enforce_lt_coord=enforce)

    def test_sample_count_of_a_wide_float(self):
        """A float of 127 bits, the most an i128 holds, counts exactly."""
        value = float.fromhex("0x1.fffffffffffffp+126")
        both(
            lambda dc: dc.get_coord(start=0, step=1, shape=(2,)).get_sample_count(value)
        )


class TestExactSliceStep:
    """An exact slice's step past an i128 is held at its limit."""

    def _stepped(self, dc):
        return dc.get_coord(start=0, step=1, shape=(2,))[:: 1 << 62][:: 1 << 62][::16]

    def test_length(self):
        """The slice holds the one sample dascore's does."""
        both(lambda dc: len(self._stepped(dc)))

    def test_held(self):
        """Its step is held, not wrapped, and its sample reads (a deviation)."""
        stepped = self._stepped(dasrust)
        assert (stepped.step, list(stepped.values)) == (2**127 - 1, [0])


class TestFloatSliceStride:
    """A float slice's stride past an i64 is held at its limit."""

    def _stepped(self, dc):
        return dc.get_coord(start=0.1, step=0.1, shape=(10,))[:: 1 << 62][::4]

    def test_length(self):
        """The slice holds the one sample dascore's does."""
        both(lambda dc: len(self._stepped(dc)))

    def test_values(self):
        """It reads that sample, where dascore's values overflow (a deviation)."""
        assert list(self._stepped(dasrust).values) == [0.1]
