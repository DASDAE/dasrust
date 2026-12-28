"""
Plans over the segments of a patch, and of patches joined in turn, whose step
is no whole number of nanoseconds: each segment counts its samples on its own
grid, as in dascore (DASDAE/dascore#2002).
"""

import itertools
import sys
import warnings
from fractions import Fraction

import dascore
import numpy as np
import pytest

import dasrust
from boundary import both

START = np.datetime64("2020-01-01", "ns")
RATES = (300, 1024, 48000)
SIZE = 192


def _patch(dc, rate, size=SIZE, **on_time):
    """A patch at a rate, counting its samples."""
    time = dc.get_coord(start=START, step=Fraction(1, rate), shape=(size,))
    coords = {"time": time} | {k: ("time", v) for k, v in on_time.items()}
    return dc.Patch(np.arange(float(size)), coords=coords, dims=("time",))


def _labels(rate, size=SIZE):
    """The labels of such a patch."""
    return _patch(dascore, rate, size).get_array("time")


def _holed(dc, how, rate, tmp_path):
    """Samples 0 to 63 and 96 to 191, held in one of several ways."""
    good = np.repeat([1, 0, 1], [64, 32, 96])
    patch = _patch(dc, rate, good=good)
    if how == "selection":
        return dc.spool(patch).select(good=(1, 1))
    parts = [patch.select(time=x, samples=True) for x in ((0, 64), (96, None))]
    joined = dc.spool(parts).concatenate(time=None)
    if how == "concatenation":
        return joined
    if how == "patch":
        return dc.spool(list(joined))
    folder = tmp_path / dc.__name__
    folder.mkdir()
    dc.write(joined[0], folder / "holed.h5", "DASDAE")
    return dc.spool(folder).update(progress=None)


def _seen(spool):
    """A spool's rows, and its patches with their labels and steps."""
    contents = spool.get_contents()
    rows = contents[["time_min", "time_max", "time_step"]]
    patches = [
        (p.data.tolist(), p.get_array("time"), p.get_coord("time").step) for p in spool
    ]
    return rows, patches


@pytest.mark.parametrize("rate", RATES)
@pytest.mark.parametrize("how", ["patch", "file", "concatenation", "selection"])
class TestSegments:
    """A plan cuts a row between its segments, each on its own grid."""

    def test_windows(self, how, rate, tmp_path):
        """Windows, of the row and of its merged stretches, overlapping or not."""

        def windows(dc):
            spool = _holed(dc, how, rate, tmp_path)
            lap = {"time": 20 / rate, "overlap": 7 / rate, "keep_partial": True}
            return [
                _seen(spool.chunk(time=32 / rate)),
                _seen(spool.chunk(time=7 / rate, keep_partial=True)),
                _seen(spool.chunk(**lap)),
                _seen(spool.chunk(time=None).chunk(time=32 / rate)),
                _seen(spool.chunk(time=32 / rate).chunk(time=None)),
            ]

        first = both(windows).value[0][1]
        # (32 samples at 300 Hz, in whole nanoseconds, are a third short)
        if rate == 1024:
            starts = [data[0] for data, *_ in first]
            assert starts == [0, 32, 96, 128, 160]
            assert all(len(data) == 32 for data, *_ in first)

    def test_ranges(self, how, rate, tmp_path):
        """Each sample of what a merge left is found by its label."""
        labels = _labels(rate)

        def found(dc):
            spool = _holed(dc, how, rate, tmp_path)
            out = []
            whole = {"time": 32 / rate, "keep_partial": True}
            for plan in (spool.chunk(time=None), spool.chunk(**whole)):
                for k in (0, 1, 62, 63, 80, 96, 97, 150, 191):
                    one = plan.select(time=(labels[k], labels[k])).chunk(time=None)
                    out.append([p.data.tolist() for p in one])
            return out

        kept = both(found).value
        each = [[[k]] for k in (0, 1, 62, 63)] + [[]]
        each += [[[k]] for k in (96, 97, 150, 191)]
        assert kept == each * 2

    def test_explicit_windows_and_cuts(self, how, rate, tmp_path):
        """Windows given as times, chunked again, and cuts of windows."""
        window = _labels(rate)[[[50, 125]]]

        def cut(dc):
            spool = _holed(dc, how, rate, tmp_path)
            return [
                _seen(spool.select(time=window).chunk(time=7 / rate)),
                _seen(spool.cut(time=window)),
                _seen(spool.chunk(time=32 / rate).cut(time=window)),
                _seen(spool.fill_gaps(time=None)),
            ]

        first, *_rest, filled = both(cut).value
        assert first[1] and [len(data) for data, *_ in filled[1]] == [SIZE]


@pytest.mark.parametrize("rate", RATES)
class TestInTurn:
    """Patches joined in turn on one fractional grid are one segment of it."""

    @pytest.mark.parametrize("cuts", [(50,), (51,), (30, 71)])
    def test_one_segment(self, rate, cuts):
        """It states its step, and selections and plans count on its grid."""

        def joined(dc):
            patch, edges = _patch(dc, rate, 100), [0, *cuts, 100]
            pairs = itertools.pairwise(edges)
            parts = [patch.select(time=x, samples=True) for x in pairs]
            spool = dc.spool(parts).concatenate(time=None)
            labels = patch.get_array("time")
            views = [
                spool,
                spool.select(time=(10, 90), samples=True),
                spool.select(time=(labels[45], labels[59])),
                spool.chunk(time=25 / rate),
            ]
            return [_seen(x) for x in views] + [
                _seen(x.chunk(time=None)) for x in views
            ]

        whole = both(joined).value[0][0]
        assert whole["time_step"].notna().all()

    @pytest.mark.parametrize("last", [97, 159])
    @pytest.mark.parametrize("then", [97, 128])
    @pytest.mark.parametrize("times", [1, 2])
    def test_a_segment_of_each(self, rate, last, then, times):
        """So are the segments that a range left of patches with holes."""
        labels = _labels(rate, 231)

        def joined(dc):
            whole = _patch(dc, rate, 231)
            cuts = ((0, 64), (96, then)), ((then, 160), (200, 231))
            parts = []
            for spans in cuts:
                held = [whole.select(time=x, samples=True) for x in spans]
                parts += dc.spool(held).concatenate(time=None)
            spool = dc.spool(parts).select(time=(labels[96], labels[last]))
            for _ in range(times):
                spool = spool.concatenate(time=None)
            return _seen(spool), _seen(spool.chunk(time=20 / rate, keep_partial=True))

        assert both(joined).value[0][0]["time_step"].notna().all()

    def test_not_where_they_overlap(self, rate):
        """Joined patches that hold samples twice state no one grid."""

        def lapped(dc):
            patch = _patch(dc, rate, 100)
            parts = ((0, 50), (40, 60), (70, 100))
            parts = [patch.select(time=x, samples=True) for x in parts]
            spool = dc.spool(parts).concatenate(time=None)
            return _seen(spool), _seen(spool.chunk(time=None))

        rows = both(lapped).value[0][0]
        assert rows["time_step"].isna().all()


@pytest.mark.parametrize("beside", [False, True])
def test_a_sample_of_no_step(beside):
    """One whose grid states a step of nothing is joined, on no grid."""

    def seen(dc):
        runs = (dascore.core.coords.Grid(0, 0, 2, 1, phase=1),)
        time = dc.get_coord(runs=runs, dtype="datetime64[ns]")
        parts = [dc.Patch(np.zeros(1), {"time": time}, ("time",))]
        parts += [_patch(dc, 1024, 8)] * beside
        spool = dc.spool(parts).concatenate(time=None)
        return _seen(spool), _seen(spool.chunk(time=1, keep_partial=True))

    held = both(seen).value[0][1]
    assert [len(data) for data, *_ in held] == [1 + 8 * beside]


@pytest.mark.parametrize("rate", RATES)
@pytest.mark.parametrize("nth", [2, 3])
def test_every_nth_sample(rate, nth):
    """Windows of windows of thinned samples count on the grid they left."""
    labels = _labels(rate, 60)

    def windows(dc):
        patch = _patch(dc, rate, 60, kind=np.arange(60) % nth)
        kept = dc.spool(patch).select(kind=(0, 0)).select(time=(labels[1], None))
        out = []
        for count in (19, 5):
            kept = kept.chunk(time=count / rate, keep_partial=True)
            out.append(_seen(kept))
        return out

    _once, twice = both(windows).value
    held = [k for data, *_ in twice[1] for k in data]
    assert held == list(range(nth, 60, nth))


@pytest.mark.parametrize("rate", RATES)
def test_an_emptied_window(rate):
    """A window of a joined spool that a sample selection emptied has no grid."""
    windows = _labels(rate, 24)[[[8, 11], [12, 14]]]

    def left(dc):
        patch = _patch(dc, rate, 24, rider=np.arange(24.0))
        spool = dc.spool(patch).concatenate(time=None).cut(time=windows)
        spool = spool.select(time=(3, 14), samples=True)
        return [p.data.tolist() for p in spool], _seen(spool.select(rider=(0, 20)))

    assert both(left).value[0] == [[11], []]


def _rounded(dc, rate, size, falling=False, to=np.round):
    """A patch whose labels are its times taken to whole nanoseconds."""
    k = np.arange(size)[:: -1 if falling else 1]
    time = START + to(k * 1e9 / rate).astype("m8[ns]")
    return dc.Patch(k * 1.0, {"time": time}, ("time",))


def _samples(spool):
    """The samples of each patch."""
    return [p.data.tolist() for p in spool]


@pytest.mark.parametrize("falling", [False, True])
@pytest.mark.parametrize("rate", [1024, 2048, 4096])
class TestRoundedLabels:
    """
    Windows of labels rounded to nanoseconds, each of which can lie on an
    exact step of its own, keep every sample in the next plan
    (DASDAE/dascore#2037).
    """

    def test_a_fill_of_windows(self, rate, falling):
        """
        No sample gives way to the fill value. (At 1024 Hz some windows of
        five or more fit no exact step, and stay patches of their own.)
        """

        def filled(dc):
            spool = dc.spool(_rounded(dc, rate, 26, falling))
            cut = [spool.chunk(time=x / rate, keep_partial=True) for x in range(2, 9)]
            return [_samples(x.fill_gaps(time=None)) for x in cut]

        for patches in both(filled).value:
            held = np.concatenate(patches)
            assert sorted(held[~np.isnan(held)]) == list(range(26))

    def test_windows_of_windows(self, rate, falling):
        """Each sample is in one of them."""

        def windows(dc):
            spool = dc.spool(_rounded(dc, rate, 26, falling))
            out = []
            for first, then in itertools.product(range(2, 9), (2, 3, 5)):
                cut = spool.chunk(time=first / rate, keep_partial=True)
                cut = cut.chunk(time=then / rate, keep_partial=True)
                out.append(_samples(cut))
            return out

        for patches in both(windows).value:
            assert sorted(itertools.chain(*patches)) == list(range(26))


def test_overlapping_windows_of_overlapping_windows():
    """Windows of rounded labels, six samples long, that miss none."""

    def windows(dc):
        spool = dc.spool(_rounded(dc, 1024, 58))
        for length in (0.004882812, 0.005859375):
            spool = spool.chunk(time=length, overlap=0.00390625, keep_partial=True)
        return _samples(spool)

    held = both(windows).value
    assert held[:2] == [[0, 1, 2, 3, 4, 5], [2, 3, 4, 5, 6, 7]]
    assert set(itertools.chain(*held)) == set(range(58))


@pytest.mark.parametrize("where", ["memory", "file"])
@pytest.mark.parametrize("rate", [300, 1024, 44100])
class TestFallingTime:
    """Plans along falling time count on the exact grid of their source."""

    SIZE = 7

    def _spool(self, dc, rate, where, tmp_path):
        """One patch along falling time."""
        patch = _rounded(dc, rate, self.SIZE, falling=True, to=np.floor)
        if where == "memory":
            return dc.spool(patch)
        folder = tmp_path / dc.__name__
        folder.mkdir()
        dc.write(patch, folder / "falling.h5", "DASDAE")
        return dc.spool(folder).update(progress=None)

    def test_ranges_of_a_fill(self, rate, where, tmp_path):
        """From any label to any other: the samples between, by their labels."""
        time = _rounded(dascore, rate, self.SIZE, True, np.floor).get_array("time")
        pairs = list(itertools.combinations_with_replacement(range(self.SIZE), 2))

        def found(dc):
            spool = self._spool(dc, rate, where, tmp_path).fill_gaps(time=None)
            views = [spool.select(time=(time[b], time[a])) for a, b in pairs]
            return [
                [(p.data.tolist(), p.get_array("time").tolist()) for p in view]
                for view in views
            ]

        samples = np.arange(self.SIZE)[::-1] * 1.0
        held = [samples[a : b + 1].tolist() for a, b in pairs]
        labels = [time[a : b + 1].tolist() for a, b in pairs]
        expected = [[x] for x in zip(held, labels, strict=True)]
        assert both(found).value == expected

    def test_windows(self, rate, where, tmp_path):
        """Each sample is in one window, under its own label."""
        time = _rounded(dascore, rate, self.SIZE, True, np.floor).get_array("time")

        def windows(dc):
            spool = self._spool(dc, rate, where, tmp_path)
            cut = [spool.chunk(time=x / rate, keep_partial=True) for x in range(1, 6)]
            return [_seen(x) for x in cut]

        for _rows, patches in both(windows).value:
            held = [k for data, *_ in patches for k in data]
            assert held == list(range(self.SIZE))[::-1]
            labels = np.concatenate([labels for _, labels, _ in patches])
            assert (labels == time).all()


def test_segments_between_grids():
    """Patches joined at no whole step apart are found by each label."""

    def found(dc):
        first = _patch(dc, 1024, 8)
        last = first.get_coord("time").max() + np.timedelta64(7123457, "ns")
        then = first.update_coords(time_min=last).update(data=np.arange(8, 16))
        (patch,) = dc.spool([first, then]).concatenate(time=None)
        spool = dc.spool([patch]).chunk(time=4 / 1024)
        ones = [spool.select(time=(x, x)) for x in patch.get_array("time")]
        return [[p.data.tolist() for p in x.chunk(time=None)] for x in ones]

    assert both(found).value == [[[k]] for k in range(16)]


def _reads(call):
    """How often a call of dasrust reads the coordinates of a source."""
    count = 0

    def note(frame, event, _):
        nonlocal count
        count += event == "call" and frame.f_code.co_name == "_select_manager"

    sys.setprofile(note)
    try:
        call()
    finally:
        sys.setprofile(None)
    return count


@pytest.mark.parametrize(
    "rate, query, count",
    [(100, {}, 0), (1024, {}, 1), (100, {"q": (1, 1)}, 1), (1024, {"q": (1, 1)}, 2)],
)
def test_reads(rate, query, count, tmp_path):
    """
    A chunk reads what the index rounds once, and once more what a selection
    on another dimension needs; it names both where it says that it read.
    """
    distance = np.arange(6.0)
    coords = {"distance": distance, "q": ("distance", distance // 2 + 1)}
    time = _patch(dascore, rate).get_coord("time")
    time = dascore.core.concat_coords(time[:64], time[96:])
    coords["time"] = time
    patch = dascore.Patch(np.zeros((160, 6)), coords, ("time", "distance"))
    patch.io.write(tmp_path / "holed.h5", "DASDAE")

    def chunked(dc):
        return len(dc.spool(tmp_path).select(**query).chunk(time=32 / rate))

    dascore.spool(tmp_path).update(progress=None)
    outcome = both(chunked)
    assert (outcome.value, bool(outcome.warnings)) == (5, bool(query))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert _reads(lambda: chunked(dasrust)) == count


def test_files_are_read(tmp_path):
    """
    A chunk reads the coordinate of a file whose steps the index rounds, in
    silence, and a cut leaves alone those that its windows miss.
    """
    labels = _labels(1024)
    folder = tmp_path / "files"
    folder.mkdir()
    for number in range(2):
        shift = np.timedelta64(number, "s")
        patch = _holed(dasrust, "patch", 1024, tmp_path)[0]
        patch = patch.update_coords(time_min=START + shift)
        dasrust.write(patch, folder / f"{number}.h5", "DASDAE")
    spool = dasrust.spool(folder).update(progress=None)
    whole = both(lambda dc: len(dc.spool(folder).chunk(time=32 / 1024)))
    assert (whole.value, whole.warnings) == (10, ())
    window = labels[[[50, 125]]]
    (folder / "1.h5").unlink()
    held = [p.data.tolist() for p in spool.cut(time=window)]
    assert held == [[*range(50, 64)], [*range(96, 126)]]


@pytest.mark.parametrize("nth", [2, 3])
def test_one_sample_of_a_selected_stretch(nth):
    """Each sample that a selection on a second coordinate left is found."""
    labels = _labels(300, 30)

    def found(dc):
        kept = np.arange(30) > nth
        spool = dc.spool(_patch(dc, 300, 30, flag=kept * 1)).select(flag=(1, 1))
        spool = spool.chunk(time=None)
        ones = [spool.select(time=(x, x)).chunk(time=None) for x in labels]
        return [[p.data.tolist() for p in x] for x in ones]

    assert both(found).value == [[]] * (nth + 1) + [[[k]] for k in range(nth + 1, 30)]


@pytest.mark.parametrize("ends", [(1, 5), (None, None)])
@pytest.mark.parametrize("times", [1, 2])
def test_overlapping_patches_joined(times, ends):
    """A chunk leaves out what two patches hold twice, however often joined."""

    def merged(dc):
        parts = [np.arange(4) + k for k in (0, 2)]
        spool = dc.spool([dc.Patch(x, {"time": x}, ("time",)) for x in parts])
        spool = spool.select(time=ends)
        for _ in range(times):
            spool = spool.concatenate(time=None)
        return [p.get_array("time").tolist() for p in spool.chunk(time=None)]

    assert both(merged).value == [list(range(ends[0] or 0, 6))]


def test_a_cut_of_joined_stations():
    """The contents end where the patches do, of two stations at 48,000 Hz."""
    parts = [
        ("B", 26, 58, 3541),
        ("A", 25, 72, 3541),
        ("B", 0, 31, 3541),
        ("A", 0, 25, 2083),
        ("B", 84, 52, 3541),
    ]
    window = START + np.array([[1654167, 1820833]]).astype("m8[ns]")

    def ends(dc):
        made = []
        for station, first, count, shift in parts:
            k = np.arange(first, first + count)
            time = START + (np.round(k * 1e9 / 48000) + shift).astype("m8[ns]")
            attrs = {"station": station}
            made.append(dc.Patch(k * 1.0, {"time": time}, ("time",), attrs))
        spool = dc.spool(made).concatenate(time=None).cut(time=window)
        last = [p.get_array("time")[-1] for p in spool]
        return last, spool.get_contents()["time_max"].tolist()

    loaded, stated = both(ends).value
    assert [x.to_datetime64() for x in stated] == loaded


@pytest.mark.parametrize("where", ["memory", "file"])
@pytest.mark.parametrize("length", [0.03, 0.004, 0.002])
def test_riders_of_segments(length, where, tmp_path):
    """
    What contents state of a second coordinate: along windows of windows that
    hold a whole segment of the patch, the range the patch has of it.
    """
    patch = _patch(dascore, 1024, 17, depth=np.cumsum(np.arange(17) % 3 + 1.0))
    whole = dascore.get_coord(start=START, step=Fraction(1, 1024), shape=(30,))
    time = dascore.core.concat_coords(whole[:8], whole[12:21])
    patch = patch.update_coords(time=time)
    patch.io.write(tmp_path / "a.h5", "DASDAE")

    def contents(dc):
        made = dc.Patch(patch.data, patch.coords, patch.dims)
        files = dc.spool(tmp_path).update(progress=None)
        spool = files if where == "file" else dc.spool(made)
        for size in (0.03, length):
            spool = spool.chunk(time=size, keep_partial=True)
        out = [spool]
        if where == "memory":  # of a file docs/deviations.md
            out.append(
                spool.cut(time=START + np.array([[1500, 9000]]).astype("m8[us]"))
            )
        return [x.get_contents()[["depth_min", "depth_max"]] for x in out]

    assert both(contents).value[0]["depth_max"].notna().any() == (length == 0.03)
