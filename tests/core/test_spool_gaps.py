"""
Spool behaviours found apart from the chains, each against dascore: how
the contents type the envelopes of a coordinate held in several kinds,
where the attrs named as a contents column are warned of, and what a
re-plan keeps of its members' runs and riders.
"""

import pickle
import shutil

import dascore
import numpy as np
import pytest

from boundary import both
from h5edits import edited, set_attr

SECOND = np.timedelta64(1, "s")
TIMES = {
    "durations": lambda: np.arange(5) * SECOND,
    "stepless_durations": lambda: np.array([0, 1, 3, 4, 7]) * SECOND,
    "numbers": lambda: np.arange(5.0) + 20,
    "stepless_numbers": lambda: np.array([0.0, 1.0, 3.0, 4.0, 7.0]),
    "datetimes": lambda: np.datetime64("2024-01-01", "ns") + np.arange(5) * SECOND,
    "no_datetimes": lambda: np.array([], dtype="datetime64[ns]"),
    "text": lambda: np.array(list("abcde")),
}


def _patch(dc, kind, k):
    """A patch timed in `kind`, or without time where None, tagged `k`."""
    attrs = {"tag": f"t{k}"}
    if kind is None:
        coords = {"distance": np.arange(3.0)}
        return dc.Patch(
            data=np.zeros(3), coords=coords, dims=("distance",), attrs=attrs
        )
    time = TIMES[kind]()
    coords = {"time": time}
    return dc.Patch(
        data=np.zeros(len(time)), coords=coords, dims=("time",), attrs=attrs
    )


def _times(spool):
    """The time envelopes a spool's contents show."""
    contents = spool.get_contents()
    return contents[["time_min", "time_max", "time_step"]]


SELECTIONS = {
    "none": None,
    "samples": ({"time": (1, None)}, {"samples": True}),
    "samples_back": ({"time": (None, -2)}, {"samples": True}),
    "relative": ({"time": (1, None)}, {"relative": True}),
    "first_tag": ({"tag": "t0"}, {}),
    "second_tag": ({"tag": "t1"}, {}),
}


class TestKinds:
    """Envelopes of time held in several kinds are typed as dascore's frame
    types them: by the values the rows give each column, then, after a
    selection, each kind's rows in their own dtype.
    """

    @pytest.mark.parametrize("selection", sorted(SELECTIONS))
    @pytest.mark.parametrize(
        "kinds",
        [
            ("durations", "stepless_numbers"),
            ("stepless_durations",),
            ("durations", "stepless_durations"),
            ("durations", "numbers", None),
            ("stepless_numbers", None),
            ("numbers", "durations", "stepless_durations"),
            ("no_datetimes",),
            ("no_datetimes", "numbers"),
            ("datetimes", "stepless_numbers", None),
            ("text", "durations"),
            ("text", "numbers"),
        ],
    )
    def test_contents(self, kinds, selection):
        """Each column's dtype and nulls, selected or not, and the patches."""
        if selection.startswith("samples") or selection == "relative":
            if kinds == ("durations", "stepless_numbers"):
                pytest.skip("a deviation: test_deviations.py::TestContents")

        def run(dc):
            spool = dc.spool([_patch(dc, kind, k) for k, kind in enumerate(kinds)])
            if (chosen := SELECTIONS[selection]) is not None:
                spool = spool.select(**chosen[0], **chosen[1])
            return _times(spool), list(spool)

        both(run)


def _colliding(dc):
    """A patch along x, and one along time stating an attr `x_min`."""
    along_x = dc.Patch(data=np.zeros(3), coords={"x": np.arange(3.0)}, dims=("x",))
    along_time = dc.Patch(
        data=np.zeros(3),
        coords={"time": np.arange(3.0)},
        dims=("time",),
        attrs={"x_min": 4.0, "tag": "a"},
    )
    return dc.spool([along_x, along_time])


class TestCollidingAttrs:
    """An attr named as a contents column is warned of wherever dascore's
    spool builds its contents to read or plan its rows, once per spool.
    """

    @pytest.mark.parametrize(
        "steps",
        [
            lambda s: list(s),
            lambda s: s[0],
            lambda s: list(s[0:1]),
            lambda s: (len(s.select(tag="a")), list(s)),
            lambda s: list(s.sort("time")),
            lambda s: s.concatenate(time=None).get_contents(),
            lambda s: list(s.chunk(time=None, on_missing_dim="drop")),
            lambda s: s.load(),
            lambda s: [list(x) for x in s.split(size=1)],
            lambda s: (s.select(tag="a") + s).get_contents(),
            lambda s: list(pickle.loads(pickle.dumps(s.select(tag="a")))),
            lambda s: (s.get_contents(), list(s), s.get_patch_names()),
        ],
        ids=[
            "iterated",
            "indexed",
            "slice_iterated",
            "root_after_a_view",
            "sorted_iterated",
            "concatenated",
            "chunked",
            "loaded",
            "split",
            "union_of_a_view",
            "view_pickled",
            "contents_then_rows",
        ],
    )
    def test_memory(self, steps):
        """A spool of patches in memory."""
        both(lambda dc: steps(_colliding(dc)))

    def test_units_of_a_coordinate_without_an_envelope(self):
        """A boolean coordinate states no envelope, so an attr named as its
        units collides with nothing.
        """

        def run(dc):
            coords = {"x": np.array([True, False, True])}
            attrs = {"x_units": "hello", "tag": "a"}
            patch = dc.Patch(
                data=np.arange(3.0), coords=coords, dims=("x",), attrs=attrs
            )
            spool = dc.spool([patch]).select(tag="a")
            return list(spool), spool.get_contents()

        both(run)

    @pytest.mark.parametrize(
        "steps",
        [
            lambda s: list(s),
            lambda s: s[-1],
            lambda s: list(s.select(time=(None, None))),
            lambda s: list(s.chunk(time=None)),
            lambda s: s.concatenate(time=None).get_contents(),
            lambda s: s.load(),
        ],
        ids=[
            "iterated",
            "indexed",
            "selected_iterated",
            "chunked",
            "concatenated",
            "loaded",
        ],
    )
    def test_file(self, tmp_path, steps):
        """A spool of a file whose root states `time_units`."""
        path = edited(tmp_path, "h5_simple_2.h5", set_attr("/", "time_units", "s"))
        both(lambda dc: steps(dc.spool(path)))


def _joined(dc, *coords):
    """Coordinates laid end to end, each a run of the result."""
    concat = dc.core.coords.concat_coords if dc is dascore else dc.concat_coords
    return concat(*coords)


def _replanned(dc, kind):
    """Patches whose distance or time holds runs, beside plain ones."""
    out = []
    if "metres" in kind:
        distance = dc.get_coord(data=np.arange(6.0), units="m")
        coords = {"distance": distance, "time": np.arange(2.0)}
        out.append(dc.Patch(data=np.zeros((6, 2)), coords=coords, dims=tuple(coords)))
    if "feet" in kind:
        runs = [np.arange(3.0) * 3 + 20.4, np.arange(3.0) * 3 + 32.4]
        distance = _joined(dc, *[dc.get_coord(data=x, units="ft") for x in runs])
        coords = {"distance": distance, "time": np.arange(2.0)}
        out.append(dc.Patch(data=np.ones((6, 2)), coords=coords, dims=tuple(coords)))
    if "time" in kind:
        runs = [np.arange(4.0), np.arange(4.0) + 10.5]
        time = _joined(dc, *[dc.get_coord(data=x) for x in runs])
        coords = {"distance": np.array([0.0, 1.0]), "time": time}
        if "rider" in kind:
            coords["label"] = ("time", np.arange(8.0) * 2)
        data = np.arange(16.0).reshape(2, 8)
        out.append(dc.Patch(data=data, coords=coords, dims=("distance", "time")))
    return out


REPLANS = {
    "distance_twice": lambda s: s.chunk(distance=2, keep_partial=True).chunk(
        distance=None
    ),
    "distance_then_time": lambda s: s.chunk(distance=None).chunk(
        time=2.5, keep_partial=True
    ),
    "time_then_distance": lambda s: s.chunk(time=None).chunk(
        distance=1.5, keep_partial=True
    ),
    "time_twice": lambda s: s.chunk(time=2.5, keep_partial=True).chunk(time=None),
    "time_thrice": lambda s: (
        s.chunk(time=2.5, keep_partial=True)
        .chunk(time=3, keep_partial=True)
        .chunk(time=None)
    ),
    "distance_twice_merged": lambda s: s.chunk(distance=None).chunk(distance=None),
    "selected_between": lambda s: (
        s.chunk(distance=None).select(time=(2, 12)).chunk(time=2, keep_partial=True)
    ),
    "union_between": lambda s: (
        (s + s).chunk(distance=None).chunk(time=2, keep_partial=True)
    ),
}


def _shown_out(out):
    """What a re-plan shows: its rows and patches, or the report it gave."""
    if not hasattr(out, "get_contents"):
        return out
    return len(out), out.get_contents(), list(out)


class TestReplans:
    """A plan's outputs keep the runs their members' coordinates hold off
    the plan's dimension, a re-plan of the same dimension cuts its members
    where their outputs' runs say, and their riders keep the selections
    they load under.
    """

    @pytest.mark.parametrize("replan", sorted(REPLANS))
    @pytest.mark.parametrize("kind", ["metres+feet", "time", "metres+feet+time"])
    def test_replanned(self, kind, replan):
        """Each re-plan of patches whose coordinates hold runs."""
        both(lambda dc: _shown_out(REPLANS[replan](dc.spool(_replanned(dc, kind)))))

    @pytest.mark.parametrize("dim", ["time", "distance"])
    @pytest.mark.parametrize("report", ["get_gaps", "get_coverage"])
    def test_reports_on_outputs(self, dim, report):
        """A report on the outputs of a plan of the other dimension."""
        other = "distance" if dim == "time" else "time"

        def run(dc):
            planned = dc.spool(_replanned(dc, "metres+feet+time")).chunk(
                **{other: None}
            )
            return getattr(planned, report)(dim)

        both(run)

    def test_concatenated_runs_in_feet(self):
        """Runs a concatenation joins are in the output's units."""

        def run(dc):
            runs = [
                ("m", [np.arange(3.0), np.arange(3.0) + 5]),
                ("ft", [np.arange(3.0) * 3 + 30, np.arange(3.0) * 3 + 45]),
            ]
            patches = []
            for units, parts in runs:
                x = _joined(dc, *[dc.get_coord(data=v, units=units) for v in parts])
                coords = {"x": x, "y": np.arange(2.0)}
                patches.append(
                    dc.Patch(data=np.zeros((6, 2)), coords=coords, dims=("x", "y"))
                )
            joined = dc.spool(patches).concatenate(x=None)
            return _shown_out(joined), joined.get_gaps("x")

        both(run)

    def test_rider_through_a_replan(self):
        """A rider selected before two chunks keeps the selection's ends."""

        def run(dc):
            coords = {"time": np.arange(12.0), "label": ("time", np.arange(12.0))}
            patch = dc.Patch(data=np.arange(12.0), coords=coords, dims=("time",))
            spool = dc.spool([patch]).select(label=(2.5, 10.5))
            return _shown_out(spool.chunk(time=2.5, keep_partial=True).chunk(time=None))

        both(run)


def _along(dc, time, **coords):
    """A patch of one distance along these times, with riders of time."""
    riding = {name: ("time", values) for name, values in coords.items()}
    data = np.zeros((1, len(time)))
    coords = {"distance": [0.0], "time": time, **riding}
    return dc.Patch(data=data, coords=coords, dims=("distance", "time"))


class TestFoundByTheChains:
    """Differences the widened spool chains found beside the gaps."""

    def test_union_of_a_trimmed_rider(self):
        """A rider of a dimension a selection trims states no step once a
        union bakes the selection in.
        """

        def run(dc):
            ridden = _along(dc, np.arange(5.0), label=np.arange(5.0) * 2)
            spool = dc.spool([ridden, _along(dc, np.arange(5.0) + 10)])
            selected = spool.select(time=(1, None), samples=True)
            joined = selected + dc.spool([_along(dc, np.arange(5.0) + 20)])
            return _shown_out(joined)

        both(run)

    def test_union_of_integers_selected_relative(self):
        """An integer coordinate a relative selection cut off its samples
        states its ends as integers once a union bakes the selection in.
        """

        def run(dc):
            numbers = [np.arange(3), np.arange(5) * 0.25 + 1]
            spool = dc.spool([_along(dc, t) for t in numbers])
            selected = spool.select(time=(-0.003, None), relative=True)
            return _shown_out(selected + dc.spool([_along(dc, np.arange(4.0) + 9)]))

        both(run)

    @pytest.mark.parametrize("tolerance", [None, 1, 3])
    def test_runs_joined_by_tolerance(self, tolerance):
        """A patch whose runs a tolerance joins loads once, as a whole."""

        def run(dc):
            time = _joined(dc, *[dc.get_coord(data=np.arange(3) + x) for x in (10, 15)])
            patch = _along(dc, time)
            return _shown_out(dc.spool([patch]).chunk(time=None, tolerance=tolerance))

        both(run)

    def test_chunked_then_concatenated(self):
        """A chunk's outputs of a patch in runs, concatenated one by one,
        each a segment of its output as a run.
        """

        def run(dc):
            spool = dc.spool(_replanned(dc, "time"))
            chunked = spool.chunk(time=2, keep_partial=True)
            return _shown_out(chunked.concatenate(time=1))

        both(run)

    def test_member_its_selections_emptied(self, tmp_path):
        """A file's member a rider selection empties merges as an empty
        patch, where its window keeps samples.
        """
        source = tmp_path / "source"
        source.mkdir()
        coords = {
            "time": np.array([1.0, 1.3, 2.0, 2.8]),
            "label": ("time", np.arange(4.0) * 2 + 1),
        }
        patch = dascore.Patch(data=np.zeros(4), coords=coords, dims=("time",))
        dascore.write(patch, source / "p.h5", "DASDAE")
        dascore.spool(source).update(progress=None)

        def run(dc):
            folder = tmp_path / dc.__name__
            shutil.copytree(source, folder)
            spool = dc.spool(folder).select(label=(4.0, 4.0))
            return [p.shape for p in spool.chunk(time=None)]

        both(run)
