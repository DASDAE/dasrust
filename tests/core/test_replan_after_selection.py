"""The fixes dascore dev took at 924c528b that dasrust follows, each against
dascore: sample counts of negative values, big-endian time labels, a
selection over a coordinate held in two kinds, and re-plans after a
selection on another dimension; with the segment starts a plan places
samples on, which following them showed.
"""

import re

import dascore
import numpy as np
import pytest
from dascore.extensions import LazyBackend, reading_onto

from boundary import both


def _shown(spool):
    """What a spool shows, its copies' paths made one."""
    contents = spool.get_contents()
    if "source_path" in contents:
        contents["source_path"] = contents["source_path"].map(
            lambda x: re.sub(r"/(dascore|dasrust)\d+/", "/<copy>/", x)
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
            with reading_onto(LazyBackend()):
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


def _numbered(dc):
    """Two contiguous patches of four channels and eight samples, their
    values their sample numbers.
    """
    times = np.datetime64("2024-01-01") + np.arange(16) * np.timedelta64(4, "ms")
    return [
        dc.Patch(
            data=np.arange(32.0).reshape(4, 8) + 100 * k,
            coords={"distance": np.arange(4.0), "time": times[8 * k : 8 * k + 8]},
            dims=("distance", "time"),
        )
        for k in range(2)
    ]


def _source(dc, where, root):
    """The numbered patches in memory, or as files indexed in a directory."""
    if where == "memory":
        return dc.spool(_numbered(dc))
    # a folder per run: ids follow paths, which the comparator pairs
    count = len(list(root.glob(f"{dc.__name__}*")))
    folder = root / f"{dc.__name__}{count}"
    folder.mkdir()
    for k, patch in enumerate(_numbered(dascore)):
        dascore.write(patch, folder / f"{k}.h5", "DASDAE")
    return dc.spool(folder).update(progress=None)


STEP = np.timedelta64(4, "ms")


class TestReplanAfterSelection:
    """A re-plan after a selection on another dimension keeps the
    selection and every sample.
    """

    @pytest.mark.parametrize("where", ["memory", "directory"])
    @pytest.mark.parametrize(
        "plan",
        [
            lambda s: s.chunk(time=8 * STEP).chunk(time=None),
            lambda s: s.chunk(time=8 * STEP).chunk(time=None).chunk(time=None),
            lambda s: s.chunk(time=8 * STEP).concatenate(time=None),
            lambda s: s.chunk(time=3 * STEP, keep_partial=True).chunk(time=None),
            lambda s: (
                s.chunk(time=3 * STEP, keep_partial=True)
                .chunk(time=5 * STEP, keep_partial=True)
                .chunk(time=None)
            ),
        ],
    )
    def test_selected_then_replanned(self, where, plan, tmp_path):
        """Selected on distance, chunked along time, chunked again."""
        both(
            lambda dc: _shown(
                plan(_source(dc, where, tmp_path).select(distance=(1, 2)))
            )
        )

    @pytest.mark.parametrize("where", ["memory", "directory"])
    def test_selection_naming_the_plan_dimension(self, where, tmp_path):
        """A selection naming time beside distance, keeping every row whole."""
        start, end = np.datetime64("2024-01-01"), np.datetime64("2024-01-02")

        def run(dc):
            spool = _source(dc, where, tmp_path).select(
                distance=(0, 9), time=(start, end)
            )
            chunked = spool.chunk(time=3 * STEP, keep_partial=True)
            return _shown(
                chunked.chunk(time=2 * STEP, keep_partial=True).chunk(time=None)
            )

        both(run)

    @pytest.mark.parametrize("where", ["memory", "directory"])
    def test_chunked_selected_replanned(self, where, tmp_path):
        """Chunked, then selected on distance, then chunked twice more."""

        def run(dc):
            spool = _source(dc, where, tmp_path).chunk(time=3 * STEP, keep_partial=True)
            spool = spool.select(distance=(1, 2)).chunk(
                time=5 * STEP, keep_partial=True
            )
            return _shown(
                spool.chunk(time=2 * STEP, keep_partial=True).chunk(time=None)
            )

        both(run)

    def test_metres_and_feet(self):
        """Patches in metres and feet, selected on time, re-chunked."""

        def run(dc):
            metres = dc.Patch(
                data=np.arange(12.0).reshape(6, 2),
                coords={"distance": np.arange(6.0), "time": np.arange(2.0)},
                dims=("distance", "time"),
            ).set_units(distance="m")
            feet = metres.update_coords(distance_min=6.0).convert_units(distance="ft")
            selected = dc.spool([metres, feet]).select(time=(1, 1))
            chunked = selected.chunk(distance=3, keep_partial=True)
            return _shown(chunked), _shown(chunked.chunk(distance=None))

        both(run)

    @pytest.mark.parametrize("selected", [False, True])
    def test_feet_in_runs(self, selected):
        """A patch in feet whose distance holds two runs, beside one in
        metres: each run's start, a label, converted with it.
        """

        def run(dc):
            joined = dc.core.coords.concat_coords if dc is dascore else dc.concat_coords
            runs = [np.arange(3.0) * 3 + 20.4, np.arange(3.0) * 3 + 32.4]
            feet = joined(*[dc.get_coord(data=x, units="ft") for x in runs])
            patches = [
                dc.Patch(
                    data=np.arange(12.0).reshape(6, 2),
                    coords={"distance": distance, "time": np.arange(2.0)},
                    dims=("distance", "time"),
                )
                for distance in (dc.get_coord(data=np.arange(6.0), units="m"), feet)
            ]
            spool = dc.spool(patches)
            spool = spool.select(time=(1, 1)) if selected else spool
            return _shown(spool.chunk(distance=1.5, keep_partial=True))

        both(run)

    def test_selected_plan_outputs(self):
        """A plan's outputs, selected on distance, chunked along time."""

        def run(dc):
            patch = dc.Patch(
                data=np.arange(24.0).reshape(2, 12),
                coords={"distance": np.arange(2.0), "time": np.arange(12.0)},
                dims=("distance", "time"),
            )
            planned = dc.spool([patch]).select(time=(2.5, 10.5)).chunk(distance=None)
            chunked = planned.select(distance=(1, 1)).chunk(time=3, keep_partial=True)
            return _shown(chunked), _shown(chunked.chunk(time=None))

        both(run)

    def test_integer_labels(self):
        """Integer labels where only some rows state where their grid starts."""

        def run(dc):
            patch = dc.Patch(
                data=np.arange(24.0).reshape(2, 12),
                coords={"distance": np.arange(2), "time": np.arange(12)},
                dims=("distance", "time"),
            )
            planned = dc.spool([patch]).chunk(distance=None)
            later = dc.spool([patch.update_coords(time_min=12)])
            return [
                _shown(s.select(distance=(1, 1)).chunk(time=3, keep_partial=True))
                for s in (planned, planned + later)
            ]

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
