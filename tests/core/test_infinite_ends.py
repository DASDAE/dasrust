"""
An infinite end of a range is open on the side it points to and leaves nothing
on the other, along times as along numbers (DASDAE/dascore#2090).
"""

import numpy as np
import pytest

import dasrust
from boundary import both

INF = np.inf
RANGES = [
    (-INF, INF),
    (-INF, None),
    (None, INF),
    (INF, None),
    (None, -INF),
    (INF, INF),
    (-INF, -INF),
    (INF, -INF),
    (np.float32(INF), None),
    (np.array(-INF), None),
]


def _loaded(spool):
    """What each patch loads, those a range empties aside."""
    out = [(p.data, p.get_array("time")) for p in spool]
    return [x for x in out if len(x[0])]


@pytest.mark.parametrize("dtype", ["f8", "i8", "M8[ns]", "M8[s]", "m8[ns]", "m8[s]"])
@pytest.mark.parametrize(
    "labels", [[1, 2, 3, 4], [7, 4, 2, 1], [1, 4, 2, 7], [3]], ids=str
)
class TestInfiniteEnds:
    """Of even, falling, unsorted labels and of one."""

    @staticmethod
    def _patch(dc, labels, dtype):
        labels = np.array(labels).astype(dtype)
        return dc.Patch(np.arange(len(labels)), {"time": labels}, ("time",))

    @pytest.mark.parametrize("relative", [False, True])
    @pytest.mark.parametrize("limits", RANGES, ids=str)
    def test_each_side(self, labels, dtype, limits, relative):
        """A patch and a spool keep all samples or none."""

        def kept(dc):
            patch = self._patch(dc, labels, dtype)
            out = patch.select(time=limits, relative=relative)
            view = dc.spool(patch).select(time=limits, relative=relative)
            plan = _loaded(view.chunk(time=None))
            return out.data, out.get_array("time"), _loaded(view), plan

        both(kept)

    @pytest.mark.parametrize("relative", [False, True])
    @pytest.mark.parametrize("missing", [np.nan, np.datetime64("NaT")], ids=str)
    def test_beside_a_missing_end_in_an_array(self, labels, dtype, missing, relative):
        """A patch takes a missing end in a 0-D array as open, as it does the scalar."""
        if np.dtype(dtype).kind not in "mM" and missing is not np.nan:
            pytest.skip("no number is a missing date")
        patch = self._patch(dasrust, labels, dtype)
        end = np.array(missing)
        for limits, left in [
            ((INF, end), []),
            ((end, -INF), []),
            ((-INF, end), patch.data.tolist()),
            ((end, end), patch.data.tolist()),
        ]:
            query = {"time": limits, "relative": relative}
            assert patch.select(**query).data.tolist() == left

    def test_beside_a_finite_end(self, labels, dtype):
        """The other end still trims, and absolute ends may come reversed."""

        def kept(dc):
            patch = self._patch(dc, labels, dtype)
            middle = np.sort(patch.get_array("time"))[len(labels) // 2]
            ranges = [(middle, INF), (INF, middle), (-INF, middle), (middle, -INF)]
            return [patch.select(time=x).data for x in ranges]

        both(kept)


@pytest.mark.parametrize("dtype", ["M8[ns]", "m8[ns]"])
def test_quantities_and_wrong_ends(dtype):
    """An infinity in seconds or percent is one; none hides a wrong end."""

    def kept(dc, limits):
        time = np.arange(4).astype(dtype)
        patch = dc.Patch(np.arange(4), {"time": time}, ("time",))
        limits = [dc.get_quantity(x) if isinstance(x, str) else x for x in limits]
        return patch.select(time=tuple(limits)).data

    for limits in [("inf s", None), (None, "inf s"), ("inf kg", None)]:
        both(lambda dc, limits=limits: kept(dc, limits))
    for limits in [(INF, None), (None, INF)]:

        def by_percent(dc, limits=limits):
            unit = dc.get_quantity("percent")
            ends = [None if x is None else x * unit for x in limits]
            return kept(dc, ends)

        both(by_percent)


def test_missing_labels_and_no_labels():
    """A range counts from no missing label, and none left keeps the units."""

    def kept(dc):
        flag = np.array([1.0, np.nan, np.nan])
        coord = dc.get_coord(data=flag, units="m")[1:]
        with np.errstate(all="ignore"):
            out, _ = coord.select((0, 1), relative=True)
        two, index = dc.get_coord(
            data=np.arange(4).reshape(2, 2).astype("M8[s]")
        ).select((INF, None))
        return len(out), str(out.units), two.shape, index

    both(kept)


def test_one_value_an_end():
    """An array as an end and a quantity as a step are refused (a deviation)."""
    coord = dasrust.get_coord(data=np.array([1.0, 4.0, 2.0]))
    ends = np.array([0.0, 4.5, 0.0])
    with pytest.raises(TypeError, match="cannot read a ndarray"):
        coord.select((ends, None))
    assert coord.select((np.array([2.0]), None))[0].values.tolist() == [4.0, 2.0]
    assert coord.select(coord.values >= ends)[0].values.tolist() == [1.0, 2.0]
    with pytest.raises(TypeError, match="cannot read a Quantity"):
        dasrust.get_coord(start=0.0, step=dasrust.get_quantity("0.1 m"), shape=10)
