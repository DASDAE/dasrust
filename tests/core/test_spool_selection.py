"""Selections replayed onto a spool's rows, against dascore."""

import re

import numpy as np
import pytest
from dascore.units import get_quantity, get_unit

from boundary import both
from core.rider_cases import materialize, rider_chain, run_rider_chain, seen


def _spool(dc, coords, dims=("x",), **attrs):
    """A spool of one patch of zeros on these coordinates."""
    shape = tuple(len(coords[d]) for d in dims)
    patch = dc.Patch(data=np.zeros(shape), coords=coords, dims=dims)
    return dc.spool([patch.update_attrs(**attrs) if attrs else patch])


class TestReview:
    """The selection findings the D3a review left open, each against dascore."""

    @pytest.mark.parametrize("bounds", [(4, 6), (1, 6), (2, 10)])
    def test_ranges_clip_at_runs(self, bounds):
        """A range ending in a hole between runs ends at the runs it reaches."""

        def run(dc):
            parts = [dc.get_coord(data=np.array(x)) for x in ([0, 1, 2], [10, 11, 12])]
            spool = _spool(dc, {"x": dc.core.concat_coords(*parts)})
            return seen(spool.select(x=bounds))

        both(run)

    def test_riders_take_the_samples_kept(self):
        """A coordinate riding a selected dimension ends on the samples kept."""
        coords = {"x": np.arange(5), "y": ("x", np.arange(5) * 10)}
        both(lambda dc: seen(_spool(dc, coords).select(x=(1, 2))))

    @pytest.mark.parametrize("bounds", [(10, 20), (1, 2), (None, -1)])
    def test_relative_after_a_selection(self, bounds):
        """A relative range counts from the ends an earlier selection left."""
        coords = {"x": np.arange(5)}
        both(
            lambda dc: seen(
                _spool(dc, coords).select(x=(1, 4)).select(x=bounds, relative=True)
            )
        )

    @pytest.mark.parametrize("units", ["m", "ft", None])
    @pytest.mark.parametrize("bounds", [(1, 2), (10, 20), (None, -1)])
    def test_relative_quantities(self, units, bounds):
        """Relative bounds of metres resolve in each row's own units."""
        m = get_quantity("m")
        quantities = tuple(None if b is None else b * m for b in bounds)

        def run(dc):
            spool = _spool(dc, {"x": np.arange(5.0)})
            if units:
                spool = dc.spool([p.set_units(x=units) for p in spool])
            return seen(spool.select(x=quantities, relative=True))

        both(run)

    def test_patterns_select_after_the_frame(self):
        """A pattern keeps its matches from a frame of every text candidate."""

        def run(dc):
            keep = _spool(dc, {"x": np.arange(3.0)}, tag="keep")
            drop = _spool(dc, {"y": np.arange(3.0)}, ("y",), tag="drop", gain=3.0)
            return seen(dc.spool([*keep, *drop]).select(tag=re.compile("keep")))

        both(run)


class TestRiders:
    """Seeded selections of coordinates sharing a dimension or on a grid."""

    @pytest.mark.parametrize("case", range(200))
    def test_seeded(self, case):
        """One spool of riders and grids, and up to three selections."""
        patches, steps = rider_chain(case)
        both(run_rider_chain, patches, steps)

    @pytest.mark.parametrize("case", range(20))
    def test_seeded_directory(self, case, tmp_path):
        """The same of the patches' files, read with their reader's hints."""
        patches, steps = rider_chain(case)
        both(run_rider_chain, patches, steps, materialize(patches, tmp_path))


class TestCounterpart:
    """Differences the D3a3 counterpart review found, each against dascore."""

    def test_float32_relative_bounds(self):
        """A float32 coordinate's relative window is resolved at float32."""
        m = get_quantity("m")

        def run(dc):
            x = np.arange(5, dtype=np.float32) * np.float32(0.1)
            spool = dc.spool([p.set_units(x="m") for p in _spool(dc, {"x": x})])
            out = spool.select(x=(-0.3 * m, 0.1 * m), relative=True)
            # dascore presents these columns as float32 (a deviation)
            ends = out.get_contents()[["x_min", "x_max"]].astype("float64")
            return len(out), ends, list(out)

        both(run)

    def test_sample_counts_in_seconds(self):
        """A time envelope's samples are counted in seconds, as dascore counts."""
        start = np.datetime64("2024-01-01", "ns")
        time = start + np.arange(8) * np.timedelta64(100, "ms")
        both(
            lambda dc: seen(
                _spool(dc, {"time": time}, ("time",))
                .select(time=(None, start + np.timedelta64(350, "ms")))
                .select(time=(-1, None), samples=True)
                .select(time=(0, None), relative=True)
            )
        )

    @pytest.mark.parametrize("name", ["time", "distance"])
    def test_candidates_decide_shown_families(self, name):
        """A family the candidates' frame hides stays hidden after a pattern."""
        start = np.datetime64("2024-01-01", "ns")
        times = start + np.arange(5) * np.timedelta64(1, "s")
        # the hot family, which hides the other where any candidate holds it
        shown, hidden = (times, np.arange(5.0))[:: 1 if name == "time" else -1]
        offset = 10 if name == "time" else np.timedelta64(10, "ns")

        def run(dc):
            drop = _spool(dc, {name: shown}, (name,), tag="drop")
            keep = _spool(dc, {name: hidden}, (name,), tag="keep")
            spool = dc.spool([*drop, *keep]).select(tag=re.compile("keep"))
            return seen(spool.select(**{name: (offset, None)}, relative=True))

        both(run)

    @pytest.mark.parametrize("then", [None, (0, 2)])
    def test_negative_percents_count_from_the_end(self, then):
        """A negative percent of a row's extent counts back from its end."""
        percent = get_quantity("percent")

        def run(dc):
            spool = _spool(dc, {"x": np.arange(5.0)})
            spool = spool.select(x=(-25 * percent, None), relative=True)
            return seen(spool if then is None else spool.select(x=then))

        both(run)


class TestUnitAttrs:
    """A unit attr's selector reads as units: any spelling of the unit."""

    VALUES = (
        "strain",
        "ϵ",
        get_quantity("strain"),
        get_unit("strain"),
        "meter/second",
        get_quantity("m/s"),
        ["strain", "meter/second", "K"],
        "foo",
        "m*",
        "m*s",
    )

    @pytest.mark.parametrize("kind", ["memory", "directory"])
    def test_spellings(self, tmp_path, kind):
        """Each spelling selects and unselects as dascore's does."""

        def tags(dc):
            base = dc.get_example_patch()
            patches = [
                base.update_attrs(data_units="strain", tag="strain"),
                base.update_attrs(data_units="m/s", tag="velocity"),
                base.update_attrs(tag="unitless"),
            ]
            spool = dc.spool(patches)
            if kind == "directory":
                path = tmp_path / dc.__name__
                path.mkdir(exist_ok=True)
                for patch in patches:
                    patch.io.write(path / f"{patch.attrs.tag}.h5", "DASDAE")
                spool = dc.spool(path).update(progress=None)
            return [
                [
                    sorted(x.attrs.tag for x in how(data_units=value))
                    for how in (spool.select, spool.unselect)
                ]
                for value in self.VALUES
            ]

        found = both(tags).value
        assert found[0] == found[2] == [["strain"], ["unitless", "velocity"]]
