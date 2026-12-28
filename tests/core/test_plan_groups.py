"""How chunks and reports keep groups of patches apart, and what they refuse."""

import tempfile
from pathlib import Path

import numpy as np
import pytest

import dasrust
from boundary import both

T0 = np.datetime64("2024-01-01", "ns")
SECOND = np.timedelta64(1, "s")


def _line(dc, x, tag="a", dims=("x",), attrs=None, **coords):
    """A patch along x, of a tag, with other coordinates."""
    coords = {"x": np.asarray(x)} | coords
    data = np.zeros([len(coords[dim]) for dim in dims]) + float(len(tag))
    data = data + np.arange(len(coords[dims[0]])).reshape(-1, *[1] * (len(dims) - 1))
    attrs = {"tag": tag} | (attrs or {})
    return dc.Patch(data, coords=coords, dims=dims, attrs=attrs)


def _rated(rate, start, tag="a", count=50):
    """What makes a patch at so many samples a unit."""
    return lambda dc: _line(dc, start + np.arange(count) / rate, tag)


def _with(x, tag="a", **coords):
    """What makes a patch along x of these coordinates."""
    return lambda dc: _line(dc, np.asarray(x, float), tag, **coords)


FIVE = np.arange(5.0)
# spools of two groups, one of which once decided how the other merges
GROUPS = {
    "rates": [_rated(10, 0), _rated(9.6, 5), _rated(10.2, 0, "b")],
    "a dimension and a coordinate": [
        _with(FIVE, "b", dims=("x", "depth"), depth=np.arange(3.0)),
        _with(FIVE, depth=("x", FIVE)),
        _with(FIVE[:4] + 5, depth=("x", FIVE[:4] + 5)),
    ],
    "text and numbers": [
        _with(FIVE, "b", aux=("x", np.array(list("abcde")))),
        _with(FIVE, aux=("x", FIVE)),
        _with(FIVE + 5, aux=("x", FIVE)),
    ],
    "text, numbers and none": [
        _with(FIVE, "b", aux=("x", np.array(list("abcde")))),
        _with(FIVE, aux=("x", FIVE)),
        _with(FIVE + 5),
    ],
    "a conflict of one group": [
        _with(FIVE, q=((), 1.0)),
        _with(FIVE + 5),
        _with(FIVE, "b", q=((), "z")),
    ],
}
PLANS = {
    "merge": lambda s: s.chunk(x=None),
    "merge, dropping": lambda s: s.chunk(x=None, conflict="drop"),
    "windows": lambda s: s.chunk(x=2, keep_partial=True, conflict="keep_first"),
    "gaps": lambda s: s.get_gaps("x"),
    "coverage": lambda s: s.get_coverage("x"),
}


def _seen(made):
    """A report, or a spool's contents and patches."""
    return (made.get_contents(), list(made)) if hasattr(made, "get_contents") else made


@pytest.mark.parametrize("plan", PLANS)
@pytest.mark.parametrize("case", GROUPS)
def test_each_group_plans_as_it_does_alone(case, plan):
    """What patches of one group hold decides nothing of another's."""
    both(lambda dc: _seen(PLANS[plan](dc.spool([make(dc) for make in GROUPS[case]]))))


def test_a_plan_of_repeated_labels():
    """Patches whose labels differ, but state no step nor identity once
    planned, are not merged along another dimension.
    """

    def planned(dc):
        patches = []
        for start in (0, 4, 60):
            # ten samples to each whole second
            time = T0 + (start + np.arange(40) // 10) * SECOND
            coords = {"distance": np.arange(6.0), "time": time}
            dims = ("distance", "time")
            patches.append(dc.Patch(np.zeros((6, 40)), coords=coords, dims=dims))
        made = dc.spool(patches).chunk(time=None).chunk(distance=None)
        assert len(made) == 3
        return _seen(made)

    both(planned)


@pytest.mark.parametrize("texts", [("", None), ("", "a"), ("", "")])
@pytest.mark.parametrize("conflict", ["raise", "drop"])
def test_a_blank_label_is_a_label(texts, conflict):
    """An empty text differs from a coordinate that is not there."""

    def merged(dc):
        patches = [
            _line(dc, FIVE + 5 * k, **({} if text is None else {"q": ((), text)}))
            for k, text in enumerate(texts)
        ]
        return _seen(dc.spool(patches).chunk(x=None, conflict=conflict))

    both(merged)


class TestMovedLabels:
    """The warning of a chunk whose grid moves labels by more than a step."""

    @pytest.mark.parametrize("size", [None, 3])
    @pytest.mark.parametrize("rate", [99.99, 99, 96, 94])
    def test_rates(self, rate, size):
        """It states the largest move, of all groups (DASDAE/dasrust#75)."""

        def chunked(dc):
            patches = [
                _rated(100, 0, count=1000),
                _rated(rate, 10, count=1000),
                _rated(100, 0, "b", 1000),
                _rated(98, 10, "b", 1000),
            ]
            return _seen(dc.spool([make(dc) for make in patches]).chunk(x=size))

        both(chunked)
        with pytest.warns(UserWarning, match="Joining moved labels by up to"):
            chunked(dasrust)

    @pytest.mark.parametrize(
        "verb, options", [("chunk", {}), ("chunk", {"tolerance": 5}), ("fill_gaps", {})]
    )
    def test_a_gap(self, verb, options):
        """A tolerance's own warning is the only one, and a fill gives none."""
        makes = [_rated(100, 0, count=1000), _rated(96, 10.03, count=1000)]

        def made(dc):
            spool = dc.spool([make(dc) for make in makes])
            return _seen(getattr(spool, verb)(x=None, **options))

        both(made)


@pytest.mark.parametrize("order", [(0, 1, 2), (2, 1, 0), (1, 0, 2)])
@pytest.mark.parametrize("size", [None, 1, 2, 3])
@pytest.mark.parametrize("conflict", ["raise", "drop", "keep_first"])
@pytest.mark.parametrize("alike", [True, False])
def test_single_samples_of_falling_labels(order, size, conflict, alike):
    """Single samples below falling ones are laid from the top down, their
    coordinates and what keep_first keeps with them.
    """

    def chunked(dc):
        parts = [([9.0, 8, 7], [1.0, 2, 3]), ([6.0], [9.0]), ([5.0], [8.0])]
        patches = []
        for k in order:
            x, aux = parts[k]
            extra = {} if alike else {"attrs": {"gain": k}, "q": ((), k * 1.0)}
            patches.append(_line(dc, x, aux=("x", np.array(aux)), **extra))
        spool = dc.spool(patches)
        return _seen(spool.chunk(x=size, conflict=conflict, keep_partial=bool(size)))

    both(chunked)


class TestSingleSamplesDown:
    """Windows of single samples cut from a descending dimension."""

    @staticmethod
    def spool(dc, source, path, rider=True, depth=False, tops=(4.0, 2.0, 1.0)):
        """Patches of two samples, one and one, each sample its own label."""
        patches = []
        for labels in ([tops[0], tops[0] - 1], [tops[1]], [tops[2]]):
            coords = {"distance": np.array(labels)}
            if rider:
                marks = np.array([f"m{x:g}" for x in labels])
                coords["mark"] = ("distance", marks)
            if depth:
                coords["depth"] = ("distance", np.array(labels))
            patches.append(dc.Patch(np.array(labels), coords, ("distance",)))
        if source == "memory":
            return dc.spool(patches)
        root = Path(tempfile.mkdtemp(prefix=dc.__name__, dir=path))
        for number, patch in enumerate(patches):
            patch.io.write(root / f"{number}.h5", "DASDAE")
        return dc.spool(root).update(progress=None)

    @pytest.mark.parametrize("rider", [True, False])
    @pytest.mark.parametrize("source", ["memory", "directory"])
    @pytest.mark.parametrize(
        ("kwargs", "labels"),
        [
            ({"distance": 2.0}, [[4, 3], [2, 1]]),
            ({"distance": 2.0, "overlap": 1.0}, [[4, 3], [3, 2], [2, 1]]),
            ({"distance": None}, [[4, 3, 2, 1]]),
        ],
        ids=["windows", "overlapping", "whole"],
    )
    def test_samples_stay_with_their_labels(
        self, tmp_path, source, rider, kwargs, labels
    ):
        """Data and riders run down with the labels."""

        def chunked(dc):
            spool = self.spool(dc, source, tmp_path, rider)
            return _seen(spool.chunk(**kwargs))

        spool = both(chunked).value[1]
        found = [patch.get_array("distance").tolist() for patch in spool]
        assert found == labels
        for patch, held in zip(spool, labels, strict=True):
            assert patch.data.tolist() == held
            if rider:
                assert patch.get_array("mark").tolist() == [f"m{x}" for x in held]

    @pytest.mark.parametrize("source", ["memory", "directory"])
    @pytest.mark.parametrize("name", ["distance", "depth"])
    def test_selected(self, tmp_path, source, name):
        """A selection of the windows, by their labels or by a rider's."""

        def selected(dc):
            spool = self.spool(dc, source, tmp_path, depth=True)
            windows = spool.chunk(distance=2.0, conflict="drop")
            return _seen(windows.select(**{name: (1.5, 2.5)}))

        (patch,) = both(selected).value[1]
        assert patch.data.tolist() == patch.get_array("distance").tolist() == [2]

    @pytest.mark.parametrize("source", ["memory", "directory"])
    def test_filled(self, tmp_path, source):
        """Windows of a stretch whose gap was filled."""

        def filled(dc):
            spool = self.spool(dc, source, tmp_path, tops=(7.0, 3.0, 2.0))
            spool = spool.fill_gaps(distance=5, fill_value=0.0)
            return list(spool.chunk(distance=2.0))

        windows = both(filled).value
        found = [(p.get_array("distance").tolist(), p.data.tolist()) for p in windows]
        assert found == [([7, 6], [7, 6]), ([5, 4], [0, 0]), ([3, 2], [3, 2])]


class TestText:
    """Patches are not chunked along text."""

    @pytest.mark.parametrize("labels", [list("abc"), ["1", "2", "3"]])
    @pytest.mark.parametrize("beside", [None, "s", "x"])
    @pytest.mark.parametrize("verb", ["chunk", "fill_gaps", "get_gaps"])
    @pytest.mark.parametrize("missing", ["raise", "drop"])
    def test_refused(self, labels, beside, verb, missing):
        """It is a ParameterError, whatever other patches hold."""

        def made(dc):
            dims = {"s": np.array(labels)}, {"s": FIVE}, {"x": FIVE}
            chosen = [dims[0]] + [x for x in dims[1:] if beside in x]
            patches = [
                dc.Patch(np.zeros(len(*x.values())), coords=x, dims=tuple(x))
                for x in chosen
            ]
            spool, how = dc.spool(patches), {"on_missing_dim": missing}
            if verb == "get_gaps":
                return spool.get_gaps("s", **how)
            how = how if verb == "chunk" else {}
            return _seen(getattr(spool, verb)(s=None, **how))

        both(made)


KINDS = {
    "integers": np.array([0, 1, 3]),
    "falling int32": np.array([9, 8, 6], "int32"),
    "floats": np.array([0, 1.1, 2, 3]),
    "times": T0 + np.array([0, 1, 3, 4]) * SECOND,
    "microseconds": (T0 + np.array([0, 1, 3]) * SECOND).astype("M8[us]"),
    "durations": np.array([0, 1, 3]) * SECOND,
}


class TestSnaps:
    """`snap_coords` of a spool whose patches hold several dimensions."""

    @pytest.mark.parametrize("reverse", [False, True])
    @pytest.mark.parametrize("names", [(), ("x",), ("z",), ("x", "z"), ("q",)])
    def test_patches_without_the_dimension(self, names, reverse):
        """Each is snapped along those it has, and one of none is left as it is."""

        def snapped(dc):
            uneven = np.array([0, 1.1, 2, 3])
            patches = [
                _line(dc, uneven),
                _line(dc, FIVE, dims=("x", "z"), z=uneven[::-1]),
                dc.Patch(np.arange(4.0), coords={"z": uneven[::-1]}, dims=("z",)),
                _line(dc, uneven, q=("x", uneven)),
            ]
            spool = dc.spool(patches).snap_coords(*names, reverse=reverse)
            return _seen(spool), _seen(spool.select(x=(0, 2)))

        both(snapped)

    @pytest.mark.parametrize("second", KINDS)
    @pytest.mark.parametrize("first", KINDS)
    def test_kinds_of_labels(self, first, second):
        """Patches of two kinds of labels are each snapped in their own."""

        def snapped(dc):
            patches = [_line(dc, KINDS[first]), _line(dc, KINDS[second])]
            return _seen(dc.spool(patches).snap_coords("x", reverse=True))

        found = both(snapped)
        assert found.error is None
        for patch, kind in zip(found.value[1], (first, second), strict=True):
            step = np.diff(patch.get_array("x").astype(float))
            assert len(step) == len(KINDS[kind]) - 1 and (step < 0).all()

    def test_steps_of_two_kinds(self):
        """Steps of numbers beside steps of times are refused."""

        def snapped(dc):
            patches = [_line(dc, FIVE), _line(dc, T0 + np.arange(4) * SECOND)]
            return len(dc.spool(patches).snap_coords("x", reverse=True))

        assert isinstance(both(snapped).error, TypeError)

    @pytest.mark.parametrize("reverse", [False, True])
    @pytest.mark.parametrize("second", [(4, 3), (3, 4), (9, 7, 6)])
    def test_a_concatenation_keeps_its_order(self, second, reverse):
        """One of patches that run both ways states what a selection leaves of
        it, and the next selection keeps it.
        """

        def snapped(dc):
            labels = [1.0, 2.0], second, [12.0, 10.5, 10.0]
            spool = dc.spool([_line(dc, np.array(x, float)) for x in labels])
            joined = spool.concatenate(x=None).select(x=(0, 2), samples=True)
            joined = joined.snap_coords("x", reverse=reverse)
            return _seen(joined), _seen(joined.select(x=(1, 2)))

        assert len(both(snapped).value[1][1]) == 1

    def test_a_coordinate_of_that_name(self):
        """One along another dimension is left as it is, its samples too."""

        def snapped(dc):
            x = np.arange(4.0)
            patches = [
                _line(dc, x),
                dc.Patch(x, coords={"y": x, "x": ("y", 3 * x)}, dims=("y",)),
            ]
            return _seen(dc.spool(patches).snap_coords("x", reverse=True))

        assert both(snapped).value[1][1].data.tolist() == [0, 1, 2, 3]


@pytest.mark.parametrize(
    "plan",
    [
        lambda s: s.concatenate(y=None),
        lambda s: s.chunk(y=None),
        lambda s: s.get_gaps("y"),
        lambda s: s.get_coverage("y"),
    ],
)
def test_labels_joined_in_other_pieces(plan):
    """Joined patches of one range go together, whatever was joined."""

    def planned(dc):
        pieces = [[0.0, 1.0], [4.0, 5.0]], [[0.0, 1.0, 4.0, 5.0]]
        patches = [
            _line(dc, np.array(x), dims=("y", "x"), y=np.arange(2.0) + 2 * k)
            for k, parts in enumerate(pieces)
            for x in parts
        ]
        joined = dc.spool(patches).concatenate(x=None)
        assert len(joined) == 2
        return _seen(plan(joined))

    both(planned)
