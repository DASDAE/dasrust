"""The fixes dascore dev took at 924c528b that daso3 follows, each against
dascore: sample counts of negative values, big-endian time labels, a
selection over a coordinate held in two kinds, and re-plans after a
selection on another dimension; with the segment starts a plan places
samples on, which following them showed.
"""

import re

import dascore
import numpy as np
import pytest
from dascore.utils.array_api import reading_lazily

from boundary import both


def _shown(spool):
    """What a spool shows, its copies' paths made one."""
    contents = spool.get_contents()
    if "source_path" in contents:
        contents["source_path"] = contents["source_path"].map(
            lambda x: re.sub(r"/(dascore|daso3)\d+/", "/<copy>/", x)
        )
    return len(spool), contents, list(spool)


class TestSampleCount:
    """A negative value counts its samples backward."""

    @pytest.mark.parametrize("value", [-1.0, -2.5, -0.1, 2.5, -9.0])
    def test_numbers(self, value):
        """A float grid's count is the positive value's, negated."""
        both(lambda dc: dc.get_coord(data=np.arange(10.0)).get_sample_count(value))

    @pytest.mark.parametrize("value", [-1, -3, np.timedelta64(-2500, "ms")])
    def test_times(self, value):
        """An exact time grid counts a negative span as samples before it."""

        def count(dc):
            coord = dc.get_coord(
                start=np.datetime64("2024-01-01"),
                step=np.timedelta64(1, "s"),
                shape=(8,),
            )
            return coord.get_sample_count(value)

        both(count)

    def test_roll_back(self):
        """A patch rolled by a negative time moves one sample back."""
        both(lambda dc: dc.get_example_patch().roll(time=-0.004).data[:, :3])


class TestBigEndianTimes:
    """Big-endian time labels read as their values, whatever their bytes."""

    @pytest.mark.parametrize("dtype", ["m8[us]", "M8[us]"])
    @pytest.mark.parametrize("values", [np.arange(5) * 64, [128, 128], [128, 64]])
    def test_labels(self, dtype, values):
        """Labels holding 128, NaT's bytes read natively, keep their grid."""
        data = np.asarray(values).astype(f">{dtype}")
        both(lambda dc: dc.get_coord(data=data))


class TestBigEndianData:
    """Data stored big-endian read lazily as they read into memory."""

    def test_lazy_reads(self, tmp_path):
        """Read lazily, and made lazy."""
        data = np.arange(12.0).reshape(3, 4).astype(">f8")
        coords = {"distance": np.arange(3.0), "time": np.arange(4.0)}
        path = tmp_path / "big_endian.h5"
        patch = dascore.Patch(data=data, coords=coords, dims=tuple(coords))
        dascore.write(patch, path, "DASDAE")

        def run(dc):
            eager = dc.read(path)[0]
            with reading_lazily("numpy"):
                read = dc.read(path)[0]
            made = eager.set_backend("lazy")
            return [(x.dtype, x.attrs.data_id, x.load()) for x in (read, made)]

        both(run)


def _two_kinds(dc, rider):
    """Patches timed in durations, numbers, then durations again, with a
    coordinate riding time where asked.
    """
    durations = np.arange(5) * np.timedelta64(1, "s")
    patches = []
    for time in (durations, np.arange(5.0), durations + np.timedelta64(10, "s")):
        coords = {"time": time}
        if rider:
            coords["label"] = ("time", np.arange(5.0))
        patches.append(dc.Patch(data=np.zeros(5), coords=coords, dims=("time",)))
    return dc.spool(patches)


class TestTwoKinds:
    """A selection over durations beside numbers replays each kind apart."""

    @pytest.mark.parametrize("rider", [False, True])
    @pytest.mark.parametrize(
        "selections",
        [
            [{"time": (1, None), "samples": True}],
            [{"time": (-2, None), "samples": True}],
            [{"time": (2, 2), "samples": True}],
            [{"time": (1, None), "relative": True}],
            [{"time": (None, -1), "relative": True}],
            [{"time": (np.inf, None), "relative": True}],
            [
                {"time": (1, None), "relative": True},
                {"time": (1, None), "samples": True},
            ],
            [
                {"time": (1, None), "samples": True},
                {"time": (1, None), "relative": True},
            ],
        ],
    )
    def test_selected(self, rider, selections):
        """Contents and patches of each selection chain."""

        def run(dc):
            spool = _two_kinds(dc, rider)
            for kwargs in selections:
                spool = spool.select(**kwargs)
            return _shown(spool)

        both(run)

    def test_durations_running_down(self):
        """Durations running down, an exact grid, beside floats running down."""

        def run(dc):
            times = [
                np.arange(4, -1, -1) * np.timedelta64(1, "ns"),
                np.arange(4.0, -1, -1),
            ]
            patches = [
                dc.Patch(data=np.zeros(5), coords={"time": t}, dims=("time",))
                for t in times
            ]
            return _shown(dc.spool(patches).select(time=(1, None), samples=True))

        both(run)


class TestSegmentStarts:
    """Each run of a coordinate places its own samples in a plan."""

    @pytest.mark.parametrize("gap", [10.5, 10.25])
    @pytest.mark.parametrize("length", [1.5, 2.5])
    def test_runs_off_each_others_grid(self, gap, length):
        """Two runs of one patch, the second off the first's grid."""

        def run(dc):
            joined = dc.core.coords.concat_coords if dc is dascore else dc.concat_coords
            runs = [np.arange(4.0), np.arange(4.0) + gap]
            x = joined(*[dc.get_coord(data=v) for v in runs])
            spool = dc.spool(
                [dc.Patch(data=np.arange(8.0), coords={"x": x}, dims=("x",))]
            )
            chunked = spool.chunk(x=length, keep_partial=True)
            return _shown(chunked), spool.get_gaps("x"), spool.get_coverage("x")

        both(run)
