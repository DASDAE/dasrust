"""
Selections of spools where a bound meets a label, and what labels hold, as
in dascore (DASDAE/dascore#2054).
"""

import pickle

import numpy as np
import pytest

import dasrust
from boundary import both

LABELS = {
    "even": np.arange(10) * 0.1,
    "single": (np.arange(10) * 0.1).astype("float32"),
    "far": 1e6 + np.arange(10) * 0.1,
    "falling": (np.arange(10) * 0.1)[::-1],
    "gap": np.concatenate([np.arange(5) * 0.1, 3 + np.arange(5) * 0.1]),
    "uneven": np.array([0.0, 0.1, 0.25, 0.7, 0.9]),
    "whole": np.arange(10),
}


def _along(dc, labels, units=None):
    """Patches along `x`, each of labels 100 past the last one's."""
    made = []
    for k in range(3):
        coord = dc.get_coord(data=labels + np.asarray(100 * k, labels.dtype))
        coord = coord if units is None else coord.set_units(units)
        data = np.arange(len(labels)) + 10 * k
        made.append(dc.Patch(data, coords={"x": coord}, dims=("x",)))
    return made


def _held(spool):
    """What a spool counts, and the samples it loads."""
    return len(spool), [p.data.tolist() for p in spool]


def _opened(dc, patches, where, path):
    """The patches in memory, or in a directory of files."""
    if where == "memory":
        return dc.spool(patches)
    folder = path / dc.__name__
    for k, patch in enumerate(patches):
        patch.io.write(folder / f"{k}.h5", "dasdae")
    return dc.spool(folder).update()


@pytest.mark.parametrize("where", ["memory", "folder"])
class TestBoundsAtTheEnds:
    """A range that ends on a patch's first or last label keeps it."""

    @pytest.mark.parametrize("labels", LABELS.values(), ids=LABELS)
    def test_rounding(self, labels, where, tmp_path):
        """A bound off a label by its last places, or by more."""

        def kept(dc):
            spool = _opened(dc, _along(dc, labels), where, tmp_path)
            low, high = float(labels.min()), float(labels.max())
            out = []
            places = [k * max(abs(high), 1) for k in (0, 1e-16, 4e-16, 1e-12, 1e-9)]
            for off in (*places, 0.01):
                for bounds in ((high + off, None), (None, low - off)):
                    out.append(_held(spool.select(x=bounds)))
                out.append(_held(spool.select(x=(high + off, 100 + low - off))))
            return out

        assert both(kept).error is None

    def test_the_last_label(self, where, tmp_path):
        """1.1 - 0.2 is past the label 0.9, which it is up to rounding."""
        spool = _opened(dasrust, _along(dasrust, LABELS["even"]), where, tmp_path)
        count, samples = _held(spool.select(x=(1.1 - 0.2, 1)))
        assert (count, samples) == (1, [[9]])

    @pytest.mark.parametrize("labels", LABELS.values(), ids=LABELS)
    def test_past_whole_numbers(self, labels, where, tmp_path):
        """A bound no 64-bit integer holds, or that rounds to such a one."""

        def kept(dc):
            patches = _along(dc, labels)
            spool = _opened(dc, patches, where, tmp_path)
            out = []
            for top in (2**64 - 1, np.uint64(2**64 - 1), 2**64, 2**70):
                for bounds in ((None, top), (1, top), (top, None)):
                    view = spool.select(x=bounds)
                    out.append(_held(view))
                    out.append(_held(pickle.loads(pickle.dumps(view))))
                    out.append(len(view.get_contents()))
                    out.append([p.select(x=bounds).data.tolist() for p in patches])
            return out

        found = both(kept).value
        everything = [p.data.tolist() for p in _along(dasrust, labels)]
        assert found[0] == (3, everything)
        assert found[3] == everything

    @pytest.mark.parametrize("units", ["km", "ft", "cm"])
    def test_units_are_converted_once(self, units, where, tmp_path):
        """A bound in the labels' own unit, and in another."""

        def kept(dc):
            unit = dc.get_quantity(units)
            made = _along(dc, LABELS["even"] + 0.3, units)
            spool = _opened(dc, made, where, tmp_path)
            out = []
            for k in range(10):
                bound = (LABELS["even"][k] + 0.3) * unit
                for given in (bound, bound.to("m")):
                    out.append(_held(spool.select(x=(given, None))))
                    out.append(_held(spool.select(x=(None, given))))
            return out

        assert both(kept).error is None


class TestLoneNull:
    """A coordinate of one NaN or NaT, which no range holds."""

    @pytest.mark.parametrize(
        ("label", "bound"),
        [
            (np.array([np.nan]), 1.0),
            (np.array([np.nan], dtype="float32"), 1.0),
            (np.array(["NaT"], dtype="M8[ns]"), np.datetime64("2020-01-01")),
            (np.array(["NaT"], dtype="m8[ns]"), np.timedelta64(1, "s")),
        ],
        ids=["f8", "f4", "date", "duration"],
    )
    def test_no_range_holds_it(self, label, bound):
        """Only a range without a bound keeps the sample."""

        def kept(dc):
            patch = dc.Patch(np.zeros(1), coords={"x": label}, dims=("x",))
            ranges = [(bound, None), (None, bound), (bound, bound), (None, None)]
            return [patch.select(x=x).data.shape for x in ranges]

        assert both(kept).value == [(0,), (0,), (0,), (1,)]


class TestNegatedClass:
    """`[!...]` in a glob is one character outside the class."""

    PATTERNS = ("AB0[!1]", "[!A]*", "AB0[^1]", "AB0[!0-1]", "A[!]0*", "[!]", "[!")

    @pytest.mark.parametrize("where", ["memory", "folder"])
    @pytest.mark.parametrize("pattern", PATTERNS)
    def test_attrs_and_labels(self, pattern, where, tmp_path):
        """Of a spool's attrs, of its text coordinates and of a patch's."""

        def kept(dc):
            names = ["AB01", "AB02", "CD01", "A!0", "!"]
            made = []
            for k, name in enumerate(names):
                coords = {"x": np.arange(2.0) + k, "code": ("x", [name] * 2)}
                patch = dc.Patch(np.arange(2) + k, coords=coords, dims=("x",))
                made.append(patch.update_attrs(tag=name))
            spool = _opened(dc, made, where, tmp_path)
            whole = dc.Patch(np.arange(5), coords={"code": names}, dims=("code",))
            return (
                _held(spool.select(tag=pattern)),
                _held(spool.select(code=pattern)),
                whole.select(code=pattern).data.tolist(),
            )

        assert both(kept).error is None

    def test_what_it_keeps(self):
        """The labels that a class without the bang leaves out."""
        labels = ["AB01", "AB02", "CD01"]
        patch = dasrust.Patch(np.arange(3), coords={"c": labels}, dims=("c",))
        assert patch.select(c="AB0[!1]").data.tolist() == [1]


class TestUnsignedPastInt64:
    """uint64 labels past the int64 a grid starts within keep no step."""

    @pytest.mark.parametrize("falling", [False, True])
    @pytest.mark.parametrize("start", [2**63 - 9, 2**63, 2**63 + 2, 2**64 - 8])
    def test_built_and_selected(self, start, falling):
        """The coordinate, reversed, and selected from past the range."""

        def built(dc):
            labels = np.array([start + 2 * k for k in range(4)], dtype="uint64")
            coord = dc.get_coord(data=labels[::-1].copy() if falling else labels)
            turned = coord[::-1] if start > 2**63 else coord
            past = [(2**64, None), (None, 2**64), (None, -1), (None, 2**70)]
            return coord, turned, [coord.select(x)[0] for x in past]

        assert both(built).error is None

    @pytest.mark.parametrize("dtype", ["int64", "uint8", "float64"])
    @pytest.mark.parametrize("bound", [2**64, 2**70, -(2**70)])
    def test_bounds_past_64_bits(self, dtype, bound):
        """Uneven labels lie below a greater whole number, not above it."""

        def kept(dc):
            coord = dc.get_coord(data=np.array([0, 1, 5], dtype=dtype))
            return [coord.select(x)[0] for x in [(bound, None), (None, bound)]]

        assert both(kept).error is None

    def test_no_step(self):
        """The labels are held as they are."""
        labels = np.array([2**63 + 2, 2**63 + 4, 2**63 + 6], dtype="uint64")
        coord = dasrust.get_coord(data=labels)
        assert coord.step is None and not coord.evenly_sampled
