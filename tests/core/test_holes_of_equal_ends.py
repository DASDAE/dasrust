"""Coordinates cut to equal ends keep holes of their own in a plan's outputs."""

import numpy as np
import pytest

import dasrust


def _with_a_hole(count):
    """Eight labels from 0 to 13, the first `count` before a hole."""
    runs = ((0.0, count), (6.0 + count, 8 - count))
    coords = [dasrust.get_coord(start=x, step=1.0, shape=(n,)) for x, n in runs]
    return dasrust.core.concat_coords(*coords)


def _patch(x, y0=0, z=4):
    """A patch of holes after `x` and `z` labels, its y from `y0`."""
    coords = {"x": _with_a_hole(x), "y": np.arange(4.0) + y0, "z": _with_a_hole(z)}
    return dasrust.Patch(np.arange(256.0).reshape(8, 4, 8), coords, ("x", "y", "z"))


@pytest.fixture(params=["memory", "files"])
def spool_of(request, tmp_path):
    """Make a spool of patches in memory, or of a file for each."""

    def make(*patches):
        if request.param == "memory":
            return dasrust.spool(list(patches))
        for i, patch in enumerate(patches):
            dasrust.write(patch, tmp_path / f"{i}.h5", "dasdae")
        return dasrust.spool(tmp_path).update()

    return make


def _labels(spool, name):
    """The labels each patch loads."""
    return [patch.get_array(name).tolist() for patch in spool]


def test_concatenate_a_sum_of_pieces_cut_by_position():
    """Rows of one identity join, whatever first label their cuts state."""

    def rows(start):
        x, y = np.array([0.0, 1.0, 2.0, 4.0]), np.arange(4.0) + start
        patch = dasrust.Patch(100 * x[:, None] + y, {"x": x, "y": y}, ("x", "y"))
        return dasrust.spool(patch)

    def cut(spool):
        return spool.select(x=(1, None), samples=True)

    spool = cut(rows(0)).chunk(y=None) + cut(rows(4).chunk(y=2))
    (out,) = spool.concatenate(y=None)
    assert out.get_array("x").tolist() == [1.0, 2.0, 4.0]
    assert out.get_array("y").tolist() == list(range(8))
    expected = 100 * out.get_array("x")[:, None] + out.get_array("y")
    np.testing.assert_array_equal(out.data, expected)


class TestHolesOfEqualEnds:
    """A range over the outputs of a plan goes by the holes of each."""

    @pytest.fixture()
    def outputs(self, spool_of):
        """Two patches of other holes in x, cut to equal ends and chunked."""
        spool = spool_of(_patch(4), _patch(6, y0=10))
        return spool.select(x=(1, 13)).chunk(y=4)

    def test_two_patches(self, outputs):
        """Each output starts at its own first label in the range."""
        out = outputs.select(x=(4, 12))
        assert out.get_contents()["x_min"].tolist() == [10.0, 4.0]
        assert _labels(out, "x") == [[10.0, 11.0, 12.0], [4.0, 5.0, 12.0]]

    def test_a_range_in_the_hole_of_one(self, outputs):
        """The other output, which holds a label there, stays."""
        assert _labels(outputs.select(x=(4.5, 5.5)), "x") == [[5.0]]

    def test_two_coordinates_of_a_patch(self, spool_of):
        """The holes of one coordinate are not those of another."""
        out = spool_of(_patch(4, z=6)).select(x=(1, 13), z=(1, 13)).chunk(y=4)
        out = out.select(x=(4, 12), z=(4.5, 5.5))
        assert _labels(out, "x") == [[10.0, 11.0, 12.0]]
        assert _labels(out, "z") == [[5.0]]

    def test_a_plan_of_the_outputs(self, outputs):
        """A chunk and a cut of the outputs in a range lose no patch."""
        out = outputs.select(x=(4.5, 5.5)).chunk(y=2)
        assert _labels(out, "y") == [[10.0, 11.0], [12.0, 13.0]]
        out = out.cut(z=[[0, 2]])
        assert out.get_contents()["x_min"].tolist() == [5.0]
        assert _labels(out, "x") == [[5.0]]
        assert _labels(out, "z") == [[0.0, 1.0, 2.0]]


class TestPlansOverSums:
    """A plan over a sum of outputs joins the patches of like holes alone."""

    @pytest.fixture(params=[4, 3], ids=["apart", "overlapping"])
    def y1(self, request):
        """Where the second patch's y starts; the first holds 0 to 3."""
        return request.param

    @pytest.fixture()
    def ranged(self, tmp_path_factory):
        """Make a spool of patches from y labels and holes, cut to equal ends."""

        def make(*holes, files=False):
            patches = [_patch(count, y0=y0) for count, y0 in holes]
            spool = dasrust.spool(patches)
            if files:
                folder = tmp_path_factory.mktemp("ranged")
                for i, patch in enumerate(patches):
                    dasrust.write(patch, folder / f"{i}.h5", "dasdae")
                spool = dasrust.spool(folder).update()
            return spool.select(x=(1, 13))

        return make

    @staticmethod
    def _held(spool):
        """The y labels each patch loads, and the labels ahead of its hole in x."""
        return [
            (patch.get_array("y").tolist(), int((patch.get_array("x") < 6).sum()))
            for patch in spool
        ]

    @pytest.fixture(params=[6, 4], ids=["other", "like"])
    def hole(self, request):
        """The labels ahead of the second patch's hole; the first has 4."""
        return request.param

    @pytest.fixture(params=[False, True], ids=["memory", "files"])
    def sums(self, request, ranged, y1, hole):
        """Sums of outputs and patches of the two holes."""

        def of(*holes):
            return ranged(*holes, files=request.param)

        first, second, joined = of((4, 0)), of((hole, y1)), of((4, -4), (4, 0))
        several = of((4, 0), (hole, y1), (4, 2 * y1))
        halves = first.chunk(y=2)
        return {
            "outputs": halves + second.chunk(y=2),
            "output and patch": halves + second,
            "patch and output": first + second.chunk(y=2),
            "joined and output": joined.chunk(y=None) + second.chunk(y=4),
            "joined and patch": joined.chunk(y=None) + second,
            "snapped and output": first.snap_coords("y") + second.chunk(y=4),
            "three": several.chunk(y=2, keep_partial=True)
            + several.chunk(y=4, keep_partial=True),
        }

    @pytest.mark.parametrize(
        "name",
        [
            "outputs",
            "output and patch",
            "patch and output",
            "joined and output",
            "joined and patch",
            "snapped and output",
        ],
    )
    def test_two_patches(self, sums, y1, hole, name):
        """Patches of like holes join; others are planned each on its own."""
        start = -4 if "joined" in name else 0
        if hole == 4:
            whole = np.arange(start, 4.0 + y1).tolist()
            assert self._held(sums[name].chunk(y=None)) == [(whole, 3)]
            return
        first, second = np.arange(start, 4.0).tolist(), (np.arange(4.0) + y1).tolist()
        assert self._held(sums[name].chunk(y=None)) == [(first, 3), (second, hole - 1)]
        cuts = [
            (y[i : i + 3], n)
            for y, n in ((first, 3), (second, hole - 1))
            for i in (0, 3)
        ]
        if start:
            cuts.insert(2, (first[6:], 3))
        cuts = [cut for cut in cuts if cut[0]]
        assert self._held(sums[name].chunk(y=3.0, keep_partial=True)) == cuts

    @pytest.mark.parametrize("hole", [6], indirect=True)
    def test_three_patches(self, sums, y1):
        """No patch joins one of another hole that lies between or over it."""
        out = self._held(sums["three"].chunk(y=None))
        assert {n for _, n in out} == {3, 5}
        for y, n in out:
            at = [0, 2 * y1] if n == 3 else [y1]
            assert set(y) <= {x + i for x in at for i in range(4)}
        assert {(x, n) for y, n in out for x in y} == {
            (x + i, n) for x, n in ((0, 3), (y1, 5), (2 * y1, 3)) for i in range(4)
        }

    def test_joined_with_an_output_of_like_holes(self, ranged, hole):
        """An output of two patches joins with one of the same hole."""
        joined = ranged((hole, -4), (hole, 0)).chunk(y=None)
        out = (joined + ranged((hole, 4)).chunk(y=4)).chunk(y=None)
        assert self._held(out) == [(np.arange(-4.0, 8).tolist(), hole - 1)]

    def test_overlapping_windows_lose_no_samples(self, ranged):
        """Windows over patches of other holes hold what each patch holds."""
        spool = ranged((4, 0)).chunk(y=4) + ranged((6, 2)).chunk(y=4)
        expected = [([0.0, 1.0], 3), ([2.0, 3.0], 3), ([2.0, 3.0], 5), ([4.0, 5.0], 5)]
        assert self._held(spool.chunk(y=2)) == expected

    def test_a_range_of_joined_patches(self, spool_of):
        """A range goes by the hole two joined patches both have."""
        joined = spool_of(_patch(4), _patch(4, y0=4)).select(x=(1, 13)).chunk(y=None)
        out = joined.select(x=(5, 12))
        assert out.get_contents()["x_min"].tolist() == [10.0]
        assert _labels(out, "x") == [[10.0, 11.0, 12.0]]
        assert len(joined.select(x=(5, 7))) == 0


class TestLabelsOfEqualEnds:
    """A plan over a sum of outputs goes by the labels each holds, not their ends."""

    ends = (1, 13)

    @pytest.fixture(params=[False, True], ids=["memory", "files"])
    def cut(self, request, tmp_path_factory):
        """Make a spool of one patch of `labels` of x, its y from `y0`, and cut it."""

        def make(labels, y0=0, **query):
            y = np.arange(2.0) + y0
            coords = {"x": np.array(labels, dtype=float), "y": y}
            patch = dasrust.Patch(np.zeros((len(labels), 2)), coords, ("x", "y"))
            spool = dasrust.spool(patch)
            if request.param:
                folder = tmp_path_factory.mktemp("cut")
                dasrust.write(patch, folder / "0.h5", "dasdae")
                spool = dasrust.spool(folder).update()
            return spool.select(**(query or {"x": self.ends}))

        return make

    @staticmethod
    def _held(spool):
        """The labels each patch loads."""
        return [
            (patch.get_array("x").tolist(), patch.get_array("y").tolist())
            for patch in spool
        ]

    def test_one_other_label(self, cut):
        """Labels of one count and equal ends which differ in one."""
        one, two = [1.0, 2.0, 4.0, 13.0], [1.0, 3.0, 4.0, 13.0]
        spool = cut([0, *one]).chunk(y=2) + cut([0, *two]).chunk(y=2)
        assert self._held(spool.chunk(y=2)) == [(one, [0, 1]), (two, [0, 1])]

    def test_equal_labels_left(self, cut):
        """What a selection removed says nothing of the labels left."""
        left = [1.0, 2.0, 4.0, 13.0]
        spool = cut([0, *left]).chunk(y=2) + cut([-1, 0, *left], 2).chunk(y=2)
        assert self._held(spool.chunk(y=None)) == [(left, [0, 1, 2, 3])]

    @pytest.mark.parametrize(
        "query", [{"x": (1, 13)}, {"x": (1, None), "samples": True}], ids=str
    )
    @pytest.mark.parametrize("planned", [False, True], ids=["views", "outputs cut"])
    def test_rows_without_an_id(self, cut, query, planned):
        """Rows of a sum which do not identify their labels are read for them."""
        one, two = [1.0, 2.0, 4.0, 13.0], [1.0, 3.0, 4.0, 13.0]

        def of(x, y0=0):
            if planned:
                return cut([0, *x], y0, x=(None, None)).chunk(y=2).select(**query)
            return cut([0, *x], y0, **query)

        spool = of(one) + of(two)
        assert self._held(spool.chunk(y=2)) == [(one, [0, 1]), (two, [0, 1])]
        out = (of(one) + of(one, 2)).chunk(y=None)
        assert self._held(out) == [(one, [0, 1, 2, 3])]

    @pytest.mark.parametrize(
        "query", [{"x": (1, 13)}, {"x": (1, None), "samples": True}], ids=str
    )
    @pytest.mark.parametrize("planned", [False, True], ids=["view", "output"])
    @pytest.mark.parametrize("flip", [False, True], ids=["first", "last"])
    def test_rows_read_by_an_earlier_plan(self, cut, query, planned, flip):
        """Such a plan's output joins a row which still states the uncut ends."""
        x = [1.0, 2.0, 4.0, 13.0]
        one = cut([0, *x], **query)
        one = one.chunk(y=None) if planned else one
        rows = cut([0, *x], 2, **query) + cut([0, *x], 4, **query)
        two = rows.chunk(y=1).chunk(y=None)
        spool = two + one if flip else one + two
        out = self._held(spool.chunk(y=3))
        assert out == [(x, [0, 1, 2]), (x, [3, 4, 5])]

    def test_only_equal_ends_are_read(self, tmp_path):
        """No file is opened where the ends tell the labels apart, or a step them."""

        def view(name, x):
            coords = {"x": np.array(x, dtype=float), "y": np.arange(2.0)}
            patch = dasrust.Patch(np.zeros((len(x), 2)), coords, ("x", "y"))
            path = tmp_path / name / "0.h5"
            path.parent.mkdir()
            dasrust.write(patch, path, "dasdae")
            spool = dasrust.spool(path.parent).update()
            return spool, path

        cases = {"ends": ([0, 1, 5], [0, 1, 6]), "even": (range(4), range(4))}
        for name, labels in cases.items():
            views = [view(f"{name}{i}", x) for i, x in enumerate(labels)]
            spool = views[0][0] + views[1][0].chunk(y=2)
            for _, path in views:
                path.unlink()
            assert len(spool.chunk(y=1)) == (4 if name == "ends" else 2)

    def test_an_even_rest(self, cut):
        """An even stretch left of uneven labels is that of an even grid."""
        left = np.arange(1.0, 14.0)
        out = cut([-3, *left]).chunk(y=2) + cut([0, *left], 2).chunk(y=2)
        assert self._held(out.chunk(y=None)) == [(left.tolist(), [0, 1, 2, 3])]
