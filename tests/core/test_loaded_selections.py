"""What `chunk` joins after several selections and after `load_coords`,
against dascore and against the same steps on the loaded patches: the gaps a
selection leaves, stations a cut leaves alike, and a coordinate with one value
beside the dimensions.
"""

import tempfile
import warnings
from pathlib import Path

import numpy as np
import pytest
from dascore.core.coords import concat_coords

import dasrust
from boundary import both

PLACES = ["memory", "files"]


def _patch(dc, start, stations, first=0, **coords):
    """Four samples from `start` of each station, counted from `first`."""
    data = first + np.arange(len(stations) * 4.0).reshape(-1, 4)
    held = {"station": np.array(stations), "time": np.arange(4.0) + start}
    beside = {name: ("station", np.array(x)) for name, x in coords.items()}
    return dc.Patch(data, coords=held | beside, dims=("station", "time"))


def _flagged(patch, flag):
    """The patch with a flag along time."""
    return patch.update_coords(good=("time", np.array(flag)))


def _folder_of(dc, patches, root):
    """A spool of the patches, written to a new folder below `root`."""
    folder = Path(tempfile.mkdtemp(dir=root))
    for num, patch in enumerate(patches):
        patch.io.write(folder / f"{num}.h5", "dasdae")
    return dc.spool(folder).update(progress=None)


@pytest.fixture(params=PLACES)
def spool_of(request, tmp_path):
    """What makes a spool of patches, in memory or of a folder of files."""

    def make(dc, patches):
        if request.param == "memory":
            return dc.spool(patches)
        return _folder_of(dc, patches, tmp_path)

    return make


def _held(spool):
    """Each patch's samples and labels, in an order of their own."""
    out = [
        (x.data.tolist(), {k: x.get_array(k).tolist() for k in x.coords.coord_map})
        for x in spool
    ]
    return sorted(out, key=repr)


def _check(spool_of, patches, *steps):
    """Both libraries give the same after these steps, as dasrust does where
    the patches are loaded before each.
    """

    def run(dc):
        spool = spool_of(dc, patches(dc))
        for step in steps:
            spool = step(spool)
        return spool.get_contents()["time_min"].tolist(), list(spool)

    _, found = both(run).value
    spool = dasrust.spool(patches(dasrust))
    for step in steps:
        spool = dasrust.spool(list(step(spool)))
    assert _held(found) == _held(spool)
    return found


def _check_loaded(spool_of, patches, *steps):
    """Results are what they are where the patches are loaded before each step,
    which dascore's are not.
    """
    spool = spool_of(dasrust, patches)
    loaded = dasrust.spool(patches)
    for step in steps:
        spool, loaded = step(spool), dasrust.spool(list(step(loaded)))
    found = list(spool)
    assert _held(found) == _held(loaded)
    return found


def _select(**kwargs):
    return lambda spool: spool.select(**kwargs)


def _load(spool):
    return spool.load_coords()


def _load_quietly(spool):
    """Load a plan's coordinates, whose stations dasrust reads too and says so."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return spool.load_coords()


def _join(spool):
    return spool.chunk(time=None)


class TestGaps:
    """`load_coords` keeps the gaps a selection on another dimension left."""

    @staticmethod
    def _patches(dc):
        return [
            _flagged(_patch(dc, 0, ["A", "B"]), [1, 1, 0, 1]),
            _flagged(_patch(dc, 4, ["A"], 8), [1, 1, 1, 1]),
        ]

    @pytest.mark.parametrize("loaded", [True, False])
    @pytest.mark.parametrize("flag_first", [True, False])
    def test_of_a_flag(self, spool_of, loaded, flag_first):
        """What a flag left out is not joined across."""
        steps = [_select(good=(1, 1)), _select(station="A")]
        steps = steps if flag_first else steps[::-1]
        load = [_load] if loaded else []
        found = _check(spool_of, self._patches, *steps, *load, _join)
        assert [x.shape for x in found] == [(1, 2), (1, 5)]

    def test_of_one_selection(self, spool_of):
        """A flag and a station selected at once."""
        steps = [_select(good=(1, 1), station="A"), _load, _join]
        found = _check(spool_of, self._patches, *steps)
        assert [x.shape for x in found] == [(1, 2), (1, 5)]

    def test_of_positions(self, spool_of):
        """Positions along time wait until the stations are read."""
        steps = [_select(time=(1, 3), samples=True), _select(station="A"), _load]
        found = _check(spool_of, self._patches, *steps)
        assert [x.shape for x in found] == [(1, 2), (1, 2)]

    def test_of_a_patch(self, spool_of):
        """The gap a patch itself has."""

        def patches(dc):
            whole = _patch(dc, 0, ["A", "B"])
            concat = dc.concat_coords if dc is dasrust else concat_coords
            runs = [dc.get_coord(start=x, step=1.0, shape=(2,)) for x in (0.0, 5.0)]
            time = concat(*runs)
            return [whole.update_coords(time=time), _patch(dc, 7, ["A"], 8)]

        found = _check(spool_of, patches, _select(station="A"), _load, _join)
        assert [x.shape for x in found] == [(1, 2), (1, 6)]

    @pytest.mark.parametrize("at_once", [True, False])
    def test_beside_a_coordinate_of_both_dimensions(self, spool_of, at_once):
        """One that lies along the stations and time reads both."""
        quality = np.arange(8.0).reshape(2, 4)
        patches = [
            x.update_coords(quality=(("station", "time"), quality[: x.shape[0]]))
            for x in self._patches(dasrust)
        ]
        asked = [{"good": (1, 1)}, {"station": "A"}]
        asked = [asked[0] | asked[1]] if at_once else asked
        steps = [*(_select(**x) for x in asked), _load, _join]
        found = _check_loaded(spool_of, patches, *steps)
        assert [x.shape for x in found] == [(1, 2), (1, 5)]


class TestPositions:
    """Stations picked by position beside the coordinates `load_coords` reads."""

    @pytest.mark.parametrize("picked", [(0, 1), (-1, None)])
    def test_after_a_load(self, spool_of, picked):
        """The ends a file states of its stations are not those of the picked."""
        channels = {"rank": [1, 2, 4], "ch": ["P", "Q", "P"]}
        patches = [
            _patch(dasrust, 0, ["D", "B", "A"], **channels),
            _patch(dasrust, 4, ["A", "A", "B"], 12, **channels),
        ]
        steps = [_select(rank=(2, 4)), _load]
        steps += [_select(station=picked, samples=True), _load, _join]
        found = _check_loaded(spool_of, patches, *steps)
        assert [x.shape for x in found] == [(1, 4), (1, 4)]

    def test_of_one_dimension_in_one_call(self, spool_of):
        """Two coordinates of the stations are refused, whatever else is asked."""
        beside = {"depth": [0, 1, 3, 7], "rank": [1, 1, 0, 1]}
        patch = _flagged(_patch(dasrust, 0, list("ABCD"), **beside), [1, 1, 0, 1])
        spool = spool_of(dasrust, [patch])
        spool = spool.select(depth=(1, 3), rank=(0, 2), samples=True)
        with pytest.raises(Exception, match="some coords share a dimension"):
            list(spool.select(good=(1, 1)).load_coords())


class TestStations:
    """Files of one station join after a selection, those of others don't."""

    @pytest.mark.parametrize("loaded", [True, False])
    def test_join_where_one_was_cut(self, spool_of, loaded):
        """One file held another station too."""

        def patches(dc):
            return [
                _patch(dc, 0, ["A", "B"], depth=[1.0, 3.0]),
                _patch(dc, 4, ["A"], 8, depth=[1.0]),
            ]

        load = [_load] if loaded else []
        (found,) = _check(spool_of, patches, _select(station="A"), *load, _join)
        assert found.shape == (1, 8)

    @pytest.mark.parametrize("then", [[], [_load], [_join], [_join, _load_quietly]])
    def test_of_equal_ends_stay_apart(self, spool_of, then):
        """Stations B and C between A and D, which the ends don't tell."""

        def patches(dc):
            names = (["A", "B", "D", "E"], ["A", "C", "D", "E"])
            return [
                _patch(dc, 4 * k, x, 16 * k, ch=["Z", "Z", "Z", "N"])
                for k, x in enumerate(names)
            ]

        found = _check(spool_of, patches, _select(ch="Z"), *then, _join)
        assert [x.shape for x in found] == [(3, 4), (3, 4)]

    @pytest.mark.parametrize("then", [[], [_load]])
    def test_told_apart_by_another_selection(self, spool_of, then):
        """A plan's stations, cut again."""

        def patches(dc):
            return [
                _patch(dc, 0, ["A", x, "Y", "Z"], 16 * k, ch=["Z", "Z", "Z", "N"])
                for k, x in enumerate("BC")
            ]

        steps = [_select(ch="Z"), _join, _select(station="[BC]"), *then, _join]
        found = _check(spool_of, patches, *steps)
        assert sorted(x.get_array("station")[0] for x in found) == ["B", "C"]

    @pytest.mark.parametrize("then", [[], [_load]])
    def test_channels_of_one_station(self, spool_of, then):
        """Equal stations of other channels are refused, not joined."""

        def patches(dc):
            return [
                _patch(dc, 0, ["A", "A", "B"], ch=["Z", "Z", "N"]),
                _patch(dc, 4, ["A", "A"], 12, ch=["Z", "N"]),
            ]

        def run(dc):
            spool = spool_of(dc, patches(dc)).select(station="A")
            for step in then:
                spool = step(spool)
            return list(spool.chunk(time=None))

        assert "ch_min" in str(both(run).error)


class TestSingleValues:
    """A step that one value beside a dimension still states, as it was cut
    from several, says nothing of it.
    """

    @staticmethod
    def _patches(dc):
        return [
            _patch(dc, 0, ["A", "B"], depth=[1.0, 3.0]),
            _patch(dc, 4, ["A", "B"], 8, depth=[1.0, 2.0]),
            _patch(dc, 8, ["A"], 16, depth=[1.0]),
        ]

    @pytest.mark.parametrize("then", [[], [_load]])
    def test_join(self, then):
        """Patches whose depths were two metres apart, one, and alone."""
        steps = [_select(depth=(1, 1)), *then, _join]
        spool_of = lambda dc, patches: dc.spool(patches)  # noqa: E731
        (found,) = _check(spool_of, self._patches, *steps)
        assert found.shape == (1, 12)

    @pytest.mark.parametrize("then", [[], [_load]])
    def test_of_files_stay_apart(self, tmp_path, then):
        """As dascore leaves files whose stations it can't tell are equal."""

        def run(dc):
            spool = _folder_of(dc, self._patches(dc), tmp_path)
            spool = spool.select(depth=(1, 1))
            for step in then:
                spool = step(spool)
            return list(spool.chunk(time=None))

        assert [x.shape for x in both(run).value] == [(1, 4)] * 3

    def test_other_values_do_not(self, spool_of):
        """Depths that differ still conflict."""

        def run(dc):
            patches = [
                _patch(dc, 0, ["A", "B"], depth=[1.0, 3.0]),
                _patch(dc, 4, ["A", "B"], 8, depth=[2.0, 4.0]),
            ]
            spool = spool_of(dc, patches).select(station="A")
            return list(spool.chunk(time=None))

        assert "depth_min" in str(both(run).error)

    def test_beside_an_emptied_patch(self, spool_of):
        """A range on a patch that a flag emptied, and one on its stations in
        the same call, leave the other patch as it is.
        """
        patches = [
            _flagged(_patch(dasrust, 4 * k, ["A", "B"], rank=[1, 2]), flag)
            for k, flag in enumerate(([1, 0, 0, 0], [1, 1, 1, 1]))
        ]
        spool = spool_of(dasrust, patches).select(time=(2, 9), good=(1, 1))
        spool = spool.select(time=(0, 8), rank=(1, 1)).load_coords()
        assert [x.get_array("time").tolist() for x in spool if x.size] == [[4, 5, 6, 7]]
