"""
The Rust API's `Spool::merge` (`crates/dasrust/src/merge`) against
`dasrust.spool(patches).chunk(<dim>=None)`, which the boundary suite keeps
equal to dascore's, through `_engine._rust_api`'s spool hook: each
output's data, coordinates, attrs and ids, the refusals, and the merges
the Rust API declines (`docs/deviations.md`, "The Rust API").
"""

import warnings

import dascore
import numpy as np
import pytest
from dascore.exceptions import AttributeMergeError, CoordMergeError
from dascore.units import get_quantity

import dasrust
from core.spool_cases import build_patch, spool_case
from dasrust import _engine
from rust_api.merge_cases import merge_case
from rust_api.test_patch import _assert_words

RUST = _engine._rust_api
HISTORIES = pytest.mark.filterwarnings("ignore:Merging patches whose histories differ")
COLLIDING = pytest.mark.filterwarnings("ignore:Attr.s. .* collide")
START = np.datetime64("2024-01-02T00:00:00", "ns")
DECLINED = "The patches were not merged"
SECOND_NS = np.timedelta64(1, "s")


def _trace(start, count, *, dtype="f4", unit="ns", late=0, **attrs):
    """A one-channel `(channel, time)` patch of 100 Hz samples from sample
    `start`, `late` microseconds after it, valued by their sample numbers.
    """
    begin = START + np.timedelta64(10 * start, "ms") + np.timedelta64(late, "us")
    begin = begin.astype(f"M8[{unit}]")
    step = np.timedelta64(10, "ms").astype(f"m8[{unit}]")
    time = dasrust.get_coord(start=begin, step=step, shape=(count,))
    data = np.arange(start, start + count).astype(dtype)[None]
    coords = {"channel": np.arange(1), "time": time}
    return dasrust.Patch(
        data=data, coords=coords, dims=("channel", "time"), attrs=attrs
    )


def _seed(code, start, count, **attrs):
    """A patch as the MiniSEED reader gives one trace: its codes along
    `seed_id`.
    """
    net, sta, loc, cha = code.split(".")
    patch = _trace(start, count, **attrs).rename_coords(channel="seed_id")
    source = f"FDSN:{net}_{sta}_{loc}_{cha[0]}_{cha[1]}_{cha[2]}"
    names = ("source_id", "network", "station", "location", "channel")
    labels = (source, net, sta, loc, cha)
    coords = {n: ("seed_id", np.array([x])) for n, x in zip(names, labels, strict=True)}
    return patch.update_coords(seed_id=np.array([code]), **coords)


def _channels(first, count, samples=10):
    """A `(channel, time)` patch of channels `first` on, over one time."""
    time = dasrust.get_coord(
        start=START, step=np.timedelta64(10, "ms"), shape=(samples,)
    )
    coords = {"channel": np.arange(first, first + count), "time": time}
    data = np.arange(count * samples, dtype="f4").reshape(count, samples) + first
    return dasrust.Patch(data=data, coords=coords, dims=("channel", "time"))


def _labelled(start, units=None, **riders):
    """`_trace(start, 10)` with a coordinate `label` riding time in
    `units`, and any others given as `(dims, values)`.
    """
    label = ("time", np.arange(10.0) + start)
    patch = _trace(start, 10).update_coords(label=label, **riders)
    return patch.set_units(label=units) if units else patch


def _along(start, count, units):
    """A `(distance,)` patch a metre apart from `start`, in `units`."""
    coords = {"distance": np.arange(start, start + count) * 1.0}
    patch = dasrust.Patch(data=np.zeros(count, "f4"), coords=coords, dims=("distance",))
    return patch.set_units(distance=units)


def _floats(start, count, step=0.25):
    """A `(channel, time)` patch of float times `step` apart."""
    coords = {"channel": [0], "time": start + np.arange(count) * step}
    data = np.ones((1, count), "f8")
    return dasrust.Patch(data=data, coords=coords, dims=("channel", "time"))


def _floats_at(labels, dtype):
    """A patch along `x` whose samples are its labels, held as `dtype`."""
    coords = {"x": np.asarray(labels, dtype)}
    return dasrust.Patch(data=labels, coords=coords, dims=("x",))


def _irregular(start, count):
    """A `(channel, time)` patch of times 10 and 11 ms apart in turn."""
    steps = np.full(count - 1, 10) + np.arange(1, count) % 2
    time = START + np.cumsum(np.r_[start, steps]).astype("m8[ms]")
    coords = {"channel": [0], "time": time}
    return dasrust.Patch(
        data=np.ones((1, count)), coords=coords, dims=("channel", "time")
    )


def _outcome(call):
    """What a call gives, or the error it raises."""
    try:
        return call(), None
    except Exception as error:
        return None, error


def _python(patches, dim="time", **selected):
    spool = dasrust.spool(patches).select(**selected)
    return list(spool.chunk(**{dim: None}))


def _whatever_moves(after):
    """Merges that move labels however far, as dascore's do: along another
    dimension than time the Rust API's own bound is a fifth of a step
    (docs/deviations.md, DASDAE/dasrust#75).
    """
    out = []
    for step in after:
        if step[0] == "merge" and step[1] != "time":
            options = step[2] if len(step) > 2 else {}
            step = ("merge", step[1], {"max_drift": float("inf")} | options)
        out.append(step)
    return out


def _rust(patches, dim="time", cut=None, **selected):
    samples = selected.pop("samples", False)
    steps = [(selected, samples)] if selected else []
    after = _whatever_moves([("merge", dim, cut or {})])
    return RUST.spool(patches, steps, after=after)[1]


def _assert_same(got, patch):
    """A Rust output matches a Python one: its data, each coordinate by
    name (dascore orders a merge's by a set), and its attrs in order.
    """
    assert got["dims"] == patch.dims
    data = np.asarray(patch.data)
    assert got["data"].dtype == data.dtype
    np.testing.assert_array_equal(got["data"], data)
    assert set(got["coords"]) == set(patch.coords.coord_map)
    for name, coord in patch.coords.coord_map.items():
        held = got["coords"][name]
        assert held["dims"] == patch.coords.dim_map[name], name
        assert held["data_id"] == coord.data_id, name
        assert held["values"].dtype == coord.values.dtype, name
        np.testing.assert_array_equal(held["values"], coord.values, err_msg=name)
        assert held["units"] == coord.units, name
        assert repr(held["step"]) == repr(coord.step), name
    dumped = patch.attrs.model_dump()
    assert list(got["attrs"]) == list(dumped)
    for key, value in got["attrs"].items():
        held = dumped[key]
        assert value == held or (value != value and held != held), key


def _assert_merged(patches, dim="time", **selected):
    """Rust merges the patches, selected, into Python's outputs, in order."""
    python = _python(patches, dim, **selected)
    rust = _rust(patches, dim, **selected)
    assert len(rust) == len(python)
    for got, patch in zip(rust, python, strict=True):
        _assert_same(got, patch)
    return rust


def _assert_after(patches, steps, dim="time"):
    """Rust merges the patches along `dim` and then takes `steps` in turn,
    each `("merge", dim)`, `("select", queries)` or `("iselect", queries)`,
    into Python's outputs, or the refusal each output's read gives.
    """
    spool = dasrust.spool(patches).chunk(**{dim: None})
    for kind, arg in steps:
        if kind == "merge":
            spool = spool.chunk(**{arg: None})
        else:
            spool = spool.select(samples=kind == "iselect", **arg)
    length, rust, _ = RUST.spool(
        patches, [], members="each", after=_whatever_moves([("merge", dim), *steps])
    )
    assert length == len(spool)
    for k, got in enumerate(rust):
        patch, error = _outcome(lambda k=k: spool[k])
        if error is not None:
            assert type(got) is type(error)
            _assert_words(got, error)
            continue
        _assert_same(got, patch)
    return rust


def _assert_options(patches, dim="time", length=None, **options):
    """Rust merges the patches along `dim`, into windows of a `length`, by
    `chunk`'s `options` as Python does: each output, or the refusal its read
    gives, or the merge's own.
    """

    def python():
        spool = dasrust.spool(patches).chunk(**{dim: length}, **options)
        return spool, len(spool)

    made, refused = _outcome(python)
    after = _whatever_moves([("merge", dim, options | {"length": length})])
    rust, declined = _outcome(
        lambda: RUST.spool(patches, [], members="each", after=after)
    )
    if refused is not None or declined is not None:
        assert type(declined) is type(refused), (refused, declined)
        _assert_words(declined, refused)
        return []
    (spool, length), (count, outputs, _) = made, rust
    assert count == length
    for k, got in enumerate(outputs):
        patch, error = _outcome(lambda k=k: spool[k])
        if error is not None:
            assert type(got) is type(error)
            _assert_words(got, error)
            continue
        _assert_same(got, patch)
    return outputs


def _assert_refused(patches, error, dim="time"):
    """Both refuse the merge with `error` and the same message."""
    with pytest.raises(error) as python:
        _python(patches, dim)
    with pytest.raises(error) as rust:
        _rust(patches, dim)
    _assert_words(rust.value, python.value)


def _assert_declined(patches, why, dim="time"):
    """Python merges the patches; Rust declines, saying why."""
    assert _python(patches, dim)
    with pytest.raises(ValueError, match=DECLINED) as rust:
        _rust(patches, dim)
    assert why in str(rust.value)


class TestMerged:
    """Members joined along time as Python joins them."""

    def test_contiguous_members_given_out_of_order(self):
        """Members join in time order, whatever order they come in."""
        patches = [_trace(100, 50), _trace(0, 100), _trace(150, 10)]
        (out,) = _assert_merged(patches)
        np.testing.assert_array_equal(out["data"][0], np.arange(160))

    def test_a_gap_starts_another_output(self):
        """Members a gap apart make two outputs."""
        outs = _assert_merged([_trace(0, 100), _trace(105, 10)])
        assert [o["data"].shape for o in outs] == [(1, 100), (1, 10)]

    def test_an_overlap_is_kept_once(self):
        """Overlapping samples are read once, from the earlier member."""
        (out,) = _assert_merged([_trace(0, 100), _trace(90, 20), _trace(20, 5)])
        np.testing.assert_array_equal(out["data"][0], np.arange(110))

    def test_times_counted_in_microseconds(self):
        """A grid of whole microseconds stays in microseconds."""
        _assert_merged([_trace(0, 10, unit="us"), _trace(10, 10, unit="us")])

    def test_float_times(self):
        """Float times on one grid join on it."""
        _assert_merged([_floats(2.5, 4), _floats(0.0, 10), _floats(3.5, 6)])

    def test_labels_the_grid_moves_join_the_data_id(self):
        """Times a tenth apart move onto the stretch's grid, which the id
        records, as `_regridded` records it.
        """
        patches = [_floats(0.0, 10, 0.1), _floats(1.0, 7, 0.1), _floats(1.7, 3, 0.1)]
        (out,) = _assert_merged(patches)
        joined = np.concatenate([p.get_coord("time").values for p in patches])
        assert not np.array_equal(out["coords"]["time"]["values"], joined)

    @pytest.mark.parametrize(
        ("dim", "step", "counts"),
        [("time", 0.001, (9, 38)), ("distance", 1.0209, (10, 10))],
    )
    def test_float_members_on_one_grid(self, dim, step, counts):
        """Float members on one grid keep the merge's id, though each
        member's own labels lie a bit off the grid's: dascore compares the
        grid with the members joined, a range from the first one's start.
        """

        def along(i, start, count):
            coords = {"channel": [0], dim: (start + np.arange(count)) * step}
            patch = dasrust.Patch(
                data=np.ones((1, count)), coords=coords, dims=("channel", dim)
            )
            return patch.update_attrs(data_id=f"id{i}", origin_id=f"o{i}")

        starts = np.cumsum((0, *counts[:-1]))
        patches = [along(i, *x) for i, x in enumerate(zip(starts, counts))]
        _assert_merged(patches, dim)

    def test_a_member_a_tenth_of_a_sample_late(self):
        """An hour starting 1 ms late moves onto its stretch's grid, which
        the id records with the time's units, `s`.
        """
        (out,) = _assert_merged([_trace(0, 100), _trace(100, 100, late=1000)])
        assert out["coords"]["time"]["units"] == get_quantity("s")

    def test_microsecond_times_the_grid_moves(self):
        """Moved microsecond labels are hashed as nanoseconds."""
        patches = [_trace(0, 10, unit="us"), _trace(10, 10, unit="us", late=1000)]
        (out,) = _assert_merged(patches)
        assert out["coords"]["time"]["values"].dtype == np.dtype("M8[us]")

    @pytest.mark.parametrize(
        "units", ["s", "ms", "10 s", "0.5 s", "m / s", "1 / s", "m ** 2", "s ** 0.5"]
    )
    def test_units_of_labels_the_grid_moves(self, units):
        """The grid's units join the id as a quantity, its magnitude and
        symbols, as `encode` spells one.
        """
        patches = [_floats(0.0, 10, 0.1), _floats(1.0, 7, 0.1)]
        _assert_merged([p.set_units(time=units) for p in patches])

    @HISTORIES
    @pytest.mark.parametrize(
        "units",
        [
            ("m", "meter"),
            ("meter", "m"),
            ("Hz", "1/s"),
            ("1/s", "Hz"),
            ("m", "s"),
            ("m", None),
            (None, "m"),
        ],
    )
    def test_units_no_member_converts(self, units):
        """Units read as one quantity, by their scale too, merge; units of
        other dimensionality, or none, are other outputs.
        """
        made = [_along(at, 5, u) for at, u in zip((0, 5), units)]
        _assert_merged(made, "distance")

    def test_distance_in_metres_the_grid_moves(self):
        """Metres a tenth of a sample off join the grid, units and all."""
        (out,) = _assert_merged([_along(0, 5, "m"), _along(5.1, 5, "m")], "distance")
        assert out["data"].shape == (10,)

    def test_a_selections_members_merge_as_selected(self):
        """A spool selected along time merges its members as cut."""
        window = (START + np.timedelta64(500, "ms"), START + np.timedelta64(1490, "ms"))
        patches = [_trace(100, 50), _trace(0, 100), _trace(150, 10)]
        (out,) = _assert_merged(patches, time=window)
        np.testing.assert_array_equal(out["data"][0], np.arange(50, 150))

    @pytest.mark.parametrize("window", [(50, 99), (20, None), (200, 300)])
    def test_members_a_selection_empties_are_dropped(self, window):
        """Members a samples selection leaves no samples are left out."""
        patches = [_trace(0, 100), _trace(100, 50)]
        _assert_merged(patches, time=window, samples=True)

    def test_transposed_members_are_other_outputs(self):
        """A member of the other dimension order is another output."""
        outs = _assert_merged(
            [_trace(0, 10), _trace(10, 10).transpose("time", "channel")]
        )
        assert len(outs) == 2

    def test_text_dimensions_are_refused(self):
        """Text labels along the merged dimension are refused alike."""
        patches = [_channels(0, 2).update_coords(channel=["a", "b"])]
        _assert_refused(patches, TypeError, "channel")

    def test_codes(self):
        """Equal codes join however wide they were stored, and others are
        refused.
        """

        def coded(start, dtype, code="a"):
            codes = ("channel", np.array([code], dtype=dtype))
            return _trace(start, 10).update_coords(sta=codes)

        _assert_merged([coded(0, "<U1"), coded(10, "<U3"), coded(20, "S5")])
        _assert_refused([coded(0, "<U1"), coded(10, "<U1", "b")], CoordMergeError)

    @COLLIDING
    @pytest.mark.parametrize("name", ["channel_units", "distance_units"])
    def test_attrs_named_for_a_coordinates_units(self, name):
        """Held differently, refused when combined or planned, as dascore's
        frame leaves out those of coordinates its rows hold.
        """
        patches = [_trace(0, 10, **{name: "a"}), _trace(10, 10, **{name: "b"})]
        refused = AttributeMergeError if name == "channel_units" else CoordMergeError
        _assert_refused(patches, refused)
        _assert_merged([_trace(0, 10, **{name: "a"}), _trace(10, 10, **{name: "a"})])

    def test_outputs_after_a_selection_keep_dascores_order(self):
        """Outputs in the order dascore plans the selected rows in."""

        def tagged(labels, tag):
            data = np.arange(len(labels), dtype="f4")
            coords = {"time": np.array(labels, "f8")}
            return dasrust.Patch(
                data=data, coords=coords, dims=("time",), attrs={"tag": tag}
            )

        patches = [
            tagged(range(20, 28), "a"),
            tagged([20, 20.75, 22, 23, 26, 27, 28, 29], "b"),
        ]
        outs = _assert_merged(patches, time=(20.5, None))
        assert [x["attrs"]["tag"] for x in outs] == ["b", "a"]

    def test_a_cut_between_unstated_runs_keeps_its_labels(self):
        """A member cut where its runs leave fewer samples than its grid
        numbers keeps the labels it holds.
        """
        runs = [
            dasrust.get_coord(data=np.array(x)) for x in ([60, 63, 66], [75, 78, 81])
        ]
        time = dasrust.concat_coords(*runs)
        patch = dasrust.Patch(
            data=np.arange(6.0), coords={"time": time}, dims=("time",)
        )
        (out,) = _assert_merged([patch], time=(None, 62))
        assert out["data"].shape == (1,)

    def test_a_patch_given_twice_is_one_member(self):
        """A spool holds a patch given twice once, as dascore's does."""
        patch = _trace(0, 10)
        _assert_merged([patch, _trace(10, 10), patch])

    def test_irregular_labels(self):
        """Labels on no grid join where they touch, as one list."""
        _assert_merged([_irregular(0, 10), _irregular(200, 10), _irregular(400, 3)])


class TestAfter:
    """A merged spool selected and merged again, as dascore merges one
    again: over the first merge's members, unless a selection by samples
    comes between (`collapse_working_df`).
    """

    @staticmethod
    def _floats(i, start, count):
        """`count` float times a second apart from `start`, valued 1000 i on."""
        coords = {"channel": [0], "time": start + np.arange(count) * 1.0}
        data = np.arange(count, dtype="f8")[None] + 1000 * i
        patch = dasrust.Patch(data=data, coords=coords, dims=("channel", "time"))
        return patch.update_attrs(data_id=f"id{i}", origin_id=f"o{i}")

    def test_merged_twice(self):
        """A second merge keeps the first's outputs: it plans over the
        members, whose seams kept the last one apart, not over the outputs.
        """
        specs = [(0.0, 10), (10.15, 10), (19.9, 10)]
        patches = [self._floats(i, *x) for i, x in enumerate(specs)]
        outs = _assert_after(patches, [("merge", "time")])
        assert [o["data"].shape for o in outs] == [(1, 20), (1, 10)]

    def test_merged_selected_and_merged(self):
        """A selection then a merge plans over the members cut to it, the
        second's own labels kept: 1 kHz traces, the second 0.1 ms late.
        """

        def trace(i, start_us, count):
            begin = START + np.timedelta64(start_us, "us")
            step = np.timedelta64(1, "ms")
            time = dasrust.get_coord(start=begin, step=step, shape=(count,))
            data = np.arange(count, dtype="f4")[None] + 1000 * i
            coords = {"channel": [0], "time": time}
            patch = dasrust.Patch(data=data, coords=coords, dims=("channel", "time"))
            return patch.update_attrs(data_id=f"id{i}", origin_id=f"o{i}")

        patches = [trace(0, 0, 19), trace(1, 18100, 37)]
        us = np.timedelta64(1, "us")
        selected = (START + 31100 * us, START + 36000 * us)
        steps = [("select", {"time": selected}), ("merge", "time")]
        (out,) = _assert_after(patches, steps)
        assert out["data"][0, 0] == 1013

    def test_a_member_the_selection_leaves_out(self):
        """Attrs that would refuse the first merge's output do not refuse
        the second's, whose members leave out the patch holding them.
        """
        patches = [
            self._floats(0, 0.0, 3).update_attrs(channel_units="a"),
            self._floats(1, 3.0, 3).update_attrs(channel_units="b"),
        ]
        steps = [("select", {"time": (0.0, 2.0)}), ("merge", "time")]
        (out,) = _assert_after(patches, steps)
        assert out["data"].shape == (1, 3)

    def test_selected_by_samples_merges_the_outputs(self):
        """A selection by samples between keeps the second merge over the
        first's outputs.
        """
        specs = [(0.0, 10), (10.15, 10), (19.9, 10)]
        patches = [self._floats(i, *x) for i, x in enumerate(specs)]
        _assert_after(patches, [("iselect", {"time": (2, -2)}), ("merge", "time")])


@HISTORIES
class TestRiders:
    """Coordinates riding the merged dimension, joined beside it."""

    @pytest.mark.parametrize("units", [None, "m"])
    def test_a_coordinate_along_time(self, units):
        """A coordinate along time joins in time order."""
        _assert_merged([_labelled(10, units), _labelled(0, units)])

    @pytest.mark.parametrize("dtypes", [("i8", "f8"), ("f4", "f8")])
    def test_a_coordinate_of_two_dtypes(self, dtypes):
        """Labels of two numeric dtypes join in the one they promote to."""
        patches = [
            _trace(start, 10).update_coords(label=("time", np.arange(10).astype(dtype)))
            for start, dtype in zip((0, 10), dtypes, strict=True)
        ]
        _assert_merged(patches)

    def test_a_coordinate_over_channel_and_time(self):
        """A 2-D coordinate joins along time's axis."""

        def ridden(start):
            lat = (("channel", "time"), np.arange(10.0)[None] + start)
            return _labelled(start, lat=lat)

        _assert_merged([ridden(10), ridden(0)])

    def test_text_along_channel(self):
        """Text codes along `channel` join, as wide as the widest."""

        def coded(first, codes):
            return _channels(first, len(codes)).update_coords(
                sta=("channel", np.array(codes))
            )

        patches = [coded(2, ["BB", "CCC"]), coded(0, ["A", "B"])]
        (out,) = _assert_merged(patches, "channel")
        assert out["coords"]["sta"]["values"].dtype == np.dtype("<U3")

    def test_codes_merged_along_channel(self):
        """Numbered channels with their codes along them merge."""

        def coded(first):
            names = ("source_id", "network", "station", "location", "component")
            codes = {
                n: ("channel", np.array([f"{n}{first}", f"{n}{first + 1}"]))
                for n in names
            }
            return _channels(first, 2).update_coords(**codes)

        (out,) = _assert_merged([coded(2), coded(0)], "channel")
        assert out["data"].shape == (4, 10)

    @pytest.mark.parametrize("units", [("m", "ft"), ("m", None)])
    def test_units_differing_are_refused(self, units):
        """A coordinate riding time in two units is refused as dascore
        refuses it; dascore's message lists the units by a set.
        """
        patches = [_labelled(0, units[0]), _labelled(10, units[1])]
        with pytest.raises(CoordMergeError) as python:
            _python(patches)
        with pytest.raises(CoordMergeError) as rust:
            _rust(patches)
        shown = "they don't all share the same units. Units found are:"
        assert shown in str(python.value)
        assert str(rust.value).split(shown)[0] == str(python.value).split(shown)[0]

    def test_time_labels_of_two_dtypes(self):
        """Integer times beside float ones join as floats."""
        patches = [
            dasrust.Patch(
                data=np.ones(3, "f4"),
                coords={"time": np.arange(3, dtype=dtype) + start},
                dims=("time",),
            )
            for start, dtype in ((0, "i8"), (3, "f8"))
        ]
        (out,) = _assert_merged(patches)
        assert out["coords"]["time"]["values"].dtype == np.float64


class TestNSLC:
    """One-channel traces as MiniSEED reads them, over several stations."""

    def test_each_station_and_channel_merges_apart(self):
        """Traces of a station attr each give an output per channel."""
        codes = [f"IU.S{k}.00.{c}" for k in range(3) for c in ("BHZ", "BHN")]
        patches = [
            _seed(code, start, 100, station=code.split(".")[1])
            for start in (200, 0, 100)
            for code in codes
        ]
        outs = _assert_merged(patches)
        assert len(outs) == len(codes)
        assert {o["data"].shape for o in outs} == {(1, 300)}

    def test_stations_stay_apart(self):
        """Traces join those of their label, as dascore's do."""
        patches = [
            _seed(f"IU.S{k}.00.BHZ", start, 100) for start in (0, 100) for k in (0, 1)
        ]
        outs = _assert_merged(patches)
        assert [o["data"].shape for o in outs] == [(1, 200)] * 2


class TestAttrs:
    """Attrs combined as `combine_patch_attrs` combines them."""

    def test_agreeing_attrs_are_kept_in_order(self):
        """Agreeing attrs follow the fields, in the first member's order."""
        patches = [
            _trace(0, 10, gain=1.0, zeta="q", data_units="m/s"),
            _trace(10, 10, zeta="q", gain=1.0, data_units="m / s"),
        ]
        (out,) = _assert_merged(patches)
        assert list(out["attrs"])[-2:] == ["gain", "zeta"]

    def test_differing_attrs_are_refused(self):
        """The planner refuses attrs the members hold differently."""
        patches = [_trace(0, 10, gain=1.0), _trace(10, 10, gain=2.0)]
        _assert_refused(patches, CoordMergeError)

    def test_an_attr_one_member_lacks_is_refused(self):
        """An attr one member lacks conflicts with one stated."""
        _assert_refused([_trace(0, 10, gain=1.0), _trace(10, 10)], CoordMergeError)

    @COLLIDING
    def test_attrs_the_plan_does_not_compare_are_refused_when_combined(self):
        """An attr named like a coordinate's column conflicts when combined."""
        patches = [_trace(0, 10, time_units="ms"), _trace(10, 10, time_units="s")]
        _assert_refused(patches, AttributeMergeError)

    def test_the_first_history_is_carried(self):
        """Differing histories merge, the first one's kept."""
        patches = [_trace(0, 10, history=("a",)), _trace(10, 10, history=("b",))]
        with pytest.warns(UserWarning, match="histories differ"):
            python = _python(patches)
        (out,) = _rust(patches)
        _assert_same(out, python[0])

    def test_ids_derive_from_the_members_in_the_order_given(self):
        """The ids follow the members and their order."""
        forward = _assert_merged([_trace(0, 10), _trace(10, 10)])
        backward = _assert_merged([_trace(10, 10), _trace(0, 10)])
        for name in ("data_id", "origin_id"):
            assert forward[0]["attrs"][name] != backward[0]["attrs"][name]

    def test_one_member_keeps_its_ids(self):
        """An output of one member is that member."""
        patch = _trace(0, 10)
        (out,) = _assert_merged([patch])
        assert out["attrs"]["data_id"] == patch.attrs.data_id


def _group(dims, ids, attrs, dim):
    """What members merged along `dim` share: the attrs that part them, the
    dimensions, and the labels of the others, by the ids of the coordinates;
    None for one without the dimension.
    """
    others = [ids[name] for name in dims if name != dim]
    kinds = [attrs.get(name) for name in dasrust.get_config().patch_kind_attrs]
    return (dims, *others, *kinds) if dim in dims else None


def _groups(spool, dim):
    """Python's spool group by group, those without the dimension first."""
    rows = {}
    for k, patch in enumerate(spool):
        ids = {name: c.data_id for name, c in patch.coords.coord_map.items()}
        key = _group(patch.dims, ids, patch.attrs.model_dump(), dim)
        rows.setdefault(key, []).append(k)
    first = sorted(rows, key=lambda key: key is not None)
    return {key: spool[np.array(rows[key])] for key in first}


def _by_group(spool, dim, length=None, **options):
    """Python's merge of each group of a spool by itself; a group too short for
    a window has none, unless all of them are.
    """
    merge = lambda own: own.chunk(**{dim: length}, **options)  # noqa: E731
    merged = {
        key: _outcome(lambda own=own: merge(own))
        for key, own in _groups(spool, dim).items()
    }
    whys = [why for _, why in merged.values() if why is not None]
    others = [why for why in whys if type(why).__name__ != "_NoOutputError"]
    if others or (whys and len(whys) == len(merged)):
        raise (others or whys)[0]
    return {key: list(outputs or []) for key, (outputs, _) in merged.items()}


def _assert_alike(patches, dim="time", cut=None, **selected):
    """Rust merges the patches, or `cut`s them into windows by these options,
    each group as Python does it by itself (docs/deviations.md,
    DASDAE/dasrust#96), whole stretches in the order of their first labels;
    refuses them with Python's class and message, or declines units dascore
    converts (L5).
    """
    cut = cut or {}
    spool = lambda: dasrust.spool(patches).select(**selected)  # noqa: E731
    python, refused = _outcome(lambda: _by_group(spool(), dim, **cut))
    rust, declined = _outcome(lambda: _rust(patches, dim, cut, **selected))
    if declined is not None and DECLINED in str(declined):
        assert "several units" in str(declined), declined
        return
    if refused is not None or declined is not None:
        assert type(declined) is type(refused), (refused, declined)
        _assert_words(declined, refused)
        return
    held, firsts = {key: [] for key in python}, {}
    for got in rust:
        ids = {name: coord["data_id"] for name, coord in got["coords"].items()}
        held[_group(got["dims"], ids, got["attrs"], dim)].append(got)
        labels = got["coords"][dim]["values"]
        firsts.setdefault(labels.dtype.kind, []).append(labels.min())
    for labels in () if cut else firsts.values():
        np.testing.assert_array_equal(labels, np.sort(labels))
    for key, outputs in python.items():
        if not cut:
            outputs.sort(key=lambda patch: patch.get_coord(dim).min())
        assert len(held[key]) == len(outputs)
        for got, patch in zip(held[key], outputs, strict=True):
            _assert_same(got, patch)


@pytest.mark.filterwarnings("ignore")
class TestSeeded:
    """Seeded cases merged as Python merges them."""

    @pytest.mark.parametrize("case", range(200))
    def test_merge_cases(self, case):
        """Members joined, overlapping and apart, in every layout."""
        patches, dim, selected = merge_case(case)
        _assert_alike(patches, dim, **selected)

    @pytest.mark.parametrize("case", range(200))
    def test_ids_read_late(self, case):
        """An output's ids, worked out when its attrs are first read, are
        the same read at once, after its samples are loaded on the pool, and
        from each output read again.
        """
        patches, dim, selected = merge_case(case)
        samples = selected.pop("samples", False)
        steps = [(selected, samples)] if selected else []
        made = {}
        for members in ("get", "load_all", "each"):
            outcome, error = _outcome(
                lambda m=members: RUST.spool(
                    patches, steps, members=m, after=_whatever_moves([("merge", dim)])
                )
            )
            if error is not None:
                return
            ids = []
            for got in outcome[1]:
                if isinstance(got, dict):
                    held = got["coords"].values()
                    ids.append((got["attrs"]["data_id"], [c["data_id"] for c in held]))
            made[members] = ids
        assert made["get"] == made["load_all"] == made["each"]

    @pytest.mark.parametrize("dim", ["time", "distance"])
    @pytest.mark.parametrize("case", range(40))
    def test_spool_cases(self, case, dim):
        """The spool cases' patches, mostly apart, along time and distance."""
        patches = [build_patch(dasrust, spec) for spec in spool_case(case)["patches"]]
        _assert_alike(patches, dim)

    @pytest.mark.parametrize("window", ["samples", "upper", "lower"])
    @pytest.mark.parametrize("dim", ["time", "distance"])
    @pytest.mark.parametrize("case", range(40))
    def test_spool_cases_selected(self, case, dim, window):
        """Selected first: past each member's first sample, or by value
        from a quarter of the labels up or to half of them.
        """
        patches = [build_patch(dasrust, spec) for spec in spool_case(case)["patches"]]
        if window == "samples":
            _assert_alike(patches, dim, samples=True, **{dim: (1, None)})
            return
        # bounds of the first family met, which the others may refuse
        held = [p.get_coord(dim).values for p in patches if dim in p.coords.coord_map]
        held = [x for x in held if held and x.dtype.kind == held[0].dtype.kind]
        labels = np.sort(np.concatenate(held)) if held else np.array([])
        if not len(labels) or labels.dtype.kind not in "iufMm":
            return
        bounds = {
            "upper": (labels[len(labels) // 4], None),
            "lower": (None, labels[len(labels) // 2]),
        }
        _assert_alike(patches, dim, **{dim: bounds[window]})


class TestOptions:
    """`chunk`'s merge options, those the Rust API merges by as Python
    does, and those it leaves to dascore.
    """

    @pytest.mark.parametrize(
        "group", [None, "shot", ["shot", "tag"], ["tag"], "tag", [], "nope"]
    )
    def test_group(self, group):
        """Members part by the attrs named, the kind attrs only where none
        are, and are refused where they disagree on one not named; a name no
        member holds is refused.
        """
        patches = [
            _trace(0, 10, shot="1"),
            _trace(10, 10, shot="1"),
            _trace(20, 10, shot="2"),
            _trace(30, 10, shot="2", tag="b"),
        ]
        outputs = _assert_options(patches, group=group)
        assert len(outputs) == (3 if group == ["shot", "tag"] else 0)

    @pytest.mark.parametrize("missing", ["raise", "drop"])
    def test_on_missing_dim(self, missing):
        """A member lacking the dimension is refused, or left out."""
        patches = [_along(0, 5, "m"), _along(5, 5, "m"), _trace(0, 10)]
        _assert_options(patches, "distance", on_missing_dim=missing)

    @pytest.mark.parametrize(
        "max_shift", [0.0, 0.1, 0.2, 0.35, 0.49, 0.5, -0.1, np.nan]
    )
    @pytest.mark.parametrize("late", [0, 1500, 3000, 4500])
    def test_max_shift(self, max_shift, late):
        """A seam that far from one step joins, its grid moving a label of
        the output; a `max_shift` past dascore's bounds is refused.
        """
        patches = [_trace(0, 10), _trace(10, 10, late=late), _trace(20, 10)]
        _assert_options(patches, max_shift=max_shift)

    @pytest.mark.filterwarnings("ignore:There is a gap in the patch")
    @pytest.mark.parametrize("steps", [0.0, 1.0, 1.5, 2.5, 4.0, np.inf, -1.0, np.nan])
    @pytest.mark.parametrize("gap", [0, 1, 2, 3])
    def test_tolerance_in_steps(self, steps, gap):
        """Seams up to that many steps wide join, the stretch's grid refit
        across them; a tolerance dascore cannot read is refused.
        """
        patches = [_trace(0, 10), _trace(10 + gap, 10), _trace(20 + 2 * gap, 10)]
        _assert_options(patches, tolerance=steps)

    def test_options_together(self):
        """Each option as given, the others' defaults kept."""
        patches = [
            _trace(0, 10, shot="1"),
            _trace(12, 10, late=3000, shot="1"),
            _trace(22, 10, shot="2"),
        ]
        _assert_options(patches, group="shot", tolerance=3.0, max_shift=0.4)

    def test_options_left_to_dascore(self):
        """A tolerance in units is merged only by dascore, which the Rust API
        says.
        """
        patches = [_trace(0, 10), _trace(10, 10)]
        after = [("merge", "time", {"tolerance": "20 ms"})]
        with pytest.raises(ValueError, match="dascore is needed") as rust:
            RUST.spool(patches, [], after=after)
        assert "tolerance" in str(rust.value)


SECOND = get_quantity("1 s")


class TestWindows:
    """Windows of a length along the dimension, as `chunk` cuts them."""

    @pytest.mark.parametrize("length", [0.1, 1, 0.25, 0.333, 2.0, 7.0])
    @pytest.mark.parametrize("overlap", [None, 0, 0.05, 0.5, -0.1])
    @pytest.mark.parametrize("partial", [False, True])
    def test_seconds(self, length, overlap, partial):
        """Plain numbers along times; an overlap past the length refused."""
        patches = [_trace(100, 50), _trace(0, 100), _trace(160, 90), _trace(250, 3)]
        options = {"length": length, "overlap": overlap, "keep_partial": partial}
        _assert_options(patches, **options)

    @pytest.mark.parametrize(
        "length",
        [
            250 * get_quantity("ms"),
            0.005 * get_quantity("min"),
            0.4 * SECOND,
            1e11 * SECOND,
            3 * get_quantity("m"),
            10 * get_quantity("percent"),
            np.inf * SECOND,
            -1 * SECOND,
        ],
    )
    def test_quantities_along_time(self, length):
        """Amounts of time; what is none, or of no time there is, is refused."""
        patches = [_trace(0, 100), _trace(100, 50), _trace(170, 80)]
        _assert_options(patches, length=length)
        _assert_options(patches, length=0.5, overlap=length)

    @pytest.mark.parametrize("units", ["m", "ft", None])
    @pytest.mark.parametrize("length", [4, 2.5, "3 m", "10 ft", "0.004 km", "2 s"])
    def test_along_distance(self, units, length):
        """Plain numbers in the dimension's units, others converted to them."""
        patches = [_along(0, 10, units), _along(10, 7, units), _along(30, 9, units)]
        length = get_quantity(length) if isinstance(length, str) else length
        _assert_options(patches, "distance", length=length, keep_partial=True)

    @pytest.mark.parametrize("size", ["10 byte", "0.02 kB", "1 MB"])
    def test_sizes(self, size):
        """As many samples as hold the size."""
        patches = [_along(0, 10, "m"), _along(10, 7, "m"), _along(30, 9, "m")]
        options = {"length": get_quantity(size), "keep_partial": True}
        assert _assert_options(patches, "distance", **options)
        _assert_options([_trace(0, 100)], length=get_quantity(size))

    def test_an_angle_is_no_length(self):
        """Radians are of no dimension, along a dimension of radians too."""
        patches = [_along(0, 10, "rad")]
        _assert_options(patches, "distance", length=2 * get_quantity("rad"))

    @pytest.mark.parametrize("length", [0, -2, np.nan, 1e-4, 100.0])
    def test_lengths_that_hold_nothing(self, length):
        """None that is positive, shorter than a sample, longer than all."""
        _assert_options([_trace(0, 10), _trace(10, 10)], length=length)

    def test_an_overlap_of_nan(self):
        """No overlap that windows can have."""
        for patch, dim in ((_trace(0, 10), "time"), (_along(0, 10, "m"), "distance")):
            for length in (None, 0.05, 4.0):
                _assert_options([patch], dim, length, overlap=np.nan)

    @pytest.mark.filterwarnings("ignore:A single sample along")
    def test_a_sample_larger_than_the_size_asked(self):
        """Windows of one sample each, without dascore's warning."""
        size = 1 * get_quantity("byte")
        assert len(_assert_options([_along(0, 10, "m")], "distance", size)) == 10

    def test_windows_are_not_asked_of_whole_stretches(self):
        """An overlap, or partial windows, without a length are refused."""
        patches = [_trace(0, 10), _trace(10, 10)]
        _assert_options(patches, overlap=0.1)
        _assert_options(patches, overlap=0.1 * SECOND)
        _assert_options(patches, keep_partial=True)
        assert _assert_options(patches, overlap=0)

    def test_irregular_labels(self):
        """Members that state no step are cut by their labels."""
        patches = [_irregular(0, 30), _trace(60, 100), _irregular(2000, 25)]
        _assert_options(patches, length=0.1)
        _assert_options(patches, length=0.1, overlap=0.02, keep_partial=True)

    @pytest.mark.parametrize("length", [2.5, 3, 4.5])
    def test_whole_numbers_with_no_step(self, length):
        """Each label is in the window its number lies in, as dascore's."""
        labels = np.array([0, 2, 7, 8, 12])
        patch = dasrust.Patch(
            data=np.arange(5.0), coords={"shot": labels}, dims=("shot",)
        )
        options = {"length": length, "keep_partial": True}
        outputs = _assert_options([patch], "shot", **options)
        windows = [labels[labels // length == k] for k in range(len(labels))]
        held = [np.asarray(got["data"]).tolist() for got in outputs]
        assert held == [np.searchsorted(labels, w).tolist() for w in windows if len(w)]

    def test_windows_merge_again(self):
        """Windows cut again, or merged back into the stretches they are of."""
        patches = [_trace(0, 100), _trace(100, 50), _trace(170, 80)]
        first = {"length": 0.5, "overlap": 0.1}
        for then in (None, 0.3):
            spool = dasrust.spool(patches).chunk(time=0.5, overlap=0.1)
            spool = spool.chunk(time=then)
            after = [("merge", "time", first), ("merge", "time", {"length": then})]
            count, outputs, _ = RUST.spool(patches, [], members="each", after=after)
            assert count == len(spool)
            for got, patch in zip(outputs, spool, strict=True):
                _assert_same(got, patch)

    @pytest.mark.parametrize("case", range(100))
    def test_seeded(self, case):
        """Windows of members joined, overlapping and apart, of all groups in
        one call.
        """
        patches, dim, _ = merge_case(case)
        rng = np.random.default_rng(1000 + case)
        kind = patches[0].get_coord(dim).dtype.kind
        step = {"f": 1.0 if dim == "distance" else 0.25, "i": 1.0}.get(kind, 0.01)
        length = float(step * rng.integers(2, 20) * rng.choice([1.0, 0.97]))
        overlap = float(length * rng.choice([0.0, 0.1, 0.5, -0.2]))
        partial = bool(rng.random() < 0.5)
        cut = {"length": length, "overlap": overlap, "keep_partial": partial}
        _assert_alike(patches, dim, cut)

    def test_the_windows_of_a_stretch_stay_together(self):
        """Stretches come in the order of their first samples, each with all of
        its windows, as dascore gives them.
        """
        patches = [_trace(100, 100, tag="late"), _trace(0, 200)]
        outputs = _assert_options(patches, length=0.6, overlap=0.1)
        firsts = [(got["data"][0, 0], got["attrs"]["tag"]) for got in outputs]
        assert firsts == [(0, ""), (50, ""), (100, ""), (100, "late")]


def _held(patches, hop, length, keep):
    """The samples of each window that starts at a multiple of `hop` ns, by
    the rule itself: of `(times, values, before, after)` of each stretch, the
    last two the times its next samples would have on either side.
    """
    out = []
    for times, values, before, after in patches:
        for start in range(times[0] // hop * hop, times[-1] + 1, hop):
            inside = (times >= start) & (times < start + length)
            whole = before < start and start + length <= after
            later = start > times[-1] - (length - hop) and start > times[0]
            if inside.any() and (whole or (keep and not later)):
                out.append(values[inside].tolist())
    return out


class TestAligned:
    """Windows from whole multiples of their distance, which dascore has not,
    against the samples the rule says each holds.
    """

    @pytest.mark.parametrize("case", range(80))
    def test_seeded(self, case):
        """Stretches a gap apart, at steps of whole nanoseconds and not."""
        rng = np.random.default_rng(case)
        rate = int(rng.choice([1, 3, 7, 100, 300, 1024]))
        begin = START - np.timedelta64(int(rng.integers(0, 10**11)), "ns")
        times = dasrust.get_coord(start=begin, step=(1, rate), shape=(600,))
        labels = times.values.astype("int64")
        whole = dasrust.Patch(
            data=np.arange(600.0)[None],
            coords={"channel": np.arange(1), "time": times},
            dims=("channel", "time"),
        )
        cuts = np.sort(rng.choice(np.arange(5, 590), 5, replace=False))
        spans = [(1, cuts[0]), (cuts[1], cuts[2]), (cuts[3], cuts[4])]
        spans = [(int(a), int(b)) for a, b in spans]
        apart = [k for k in range(3) if k == 0 or spans[k][0] - spans[k - 1][1] > 2]
        spans = [spans[k] for k in apart]
        patches = [whole.select(time=span, samples=True) for span in spans]
        hop = max(1, int(10**9 * rng.integers(1, 400) / rate / rng.choice([2, 3, 7])))
        overlap = int(hop * rng.choice([0, 0, 0.5, 2.3, -0.5]))
        length, keep = hop + overlap, bool(case % 2)
        stretches = [
            (labels[a:b], np.arange(a, b), labels[a - 1], labels[b]) for a, b in spans
        ]
        want = _held(stretches, hop, length, keep)
        options = {
            "length": length / 1e9,
            "overlap": overlap / 1e9,
            "keep_partial": keep,
            "align": True,
        }
        given = [patches[k] for k in rng.permutation(len(patches))]
        run = lambda: RUST.spool(given, [], after=[("merge", "time", options)])  # noqa: E731
        if not want:
            with pytest.raises(dasrust.exceptions.ChunkError):
                run()
            return
        _, outputs, _ = run()
        assert [got["data"][0].tolist() for got in outputs] == want

    def test_stations_share_their_windows(self):
        """Gaps, and a clock 13 ms late, move no window."""
        patches = [
            _seed("IU.S1.00.BHZ", 0, 1000),
            _seed("IU.S2.00.BHZ", 0, 470),
            _seed("IU.S2.00.BHZ", 530, 470),
            _seed("IU.S3.00.BHZ", 0, 1000, late=13_000),
        ]
        options = {"length": 1.0, "align": True, "group": "seed_id"}
        _, outputs, _ = RUST.spool(patches, [], after=[("merge", "time", options)])
        starts = {}
        for got in outputs:
            (code,) = got["coords"]["seed_id"]["values"]
            times = got["coords"]["time"]["values"]
            assert len(times) == 100
            starts.setdefault(code, []).append((times[0] - START) / SECOND_NS)
        assert starts["IU.S1.00.BHZ"] == list(range(10))
        assert starts["IU.S2.00.BHZ"] == [0, 1, 2, 3, 6, 7, 8, 9]
        # (its first window lacks a whole sample at the start)
        assert starts["IU.S3.00.BHZ"] == [k + 0.003 for k in range(1, 10)]

    @pytest.mark.parametrize("sign", [1.0, -1.0])
    def test_along_distance(self, sign):
        """Multiples count from zero, whichever way the labels run."""
        labels = sign * (np.arange(50) * 0.7 - 10)
        patch = dasrust.Patch(
            data=np.arange(50.0), coords={"distance": labels}, dims=("distance",)
        )
        after = [("merge", "distance", {"length": 5.0, "align": True})]
        _, outputs, _ = RUST.spool([patch], [], after=after)
        want = [
            np.flatnonzero((sign * labels >= 5 * k) & (sign * labels < 5 * k + 5))
            for k in range(-2, 5)
        ]
        assert [got["data"].tolist() for got in outputs] == [w.tolist() for w in want]

    def test_labels_of_no_step(self):
        """Are cut by the multiples between them, parts of windows kept."""
        labels = np.array([3, 4, 7, 11, 12, 19])
        patch = dasrust.Patch(
            data=labels * 1.0, coords={"shot": labels}, dims=("shot",)
        )
        after = [("merge", "shot", {"length": 5, "align": True})]
        _, outputs, _ = RUST.spool([patch], [], after=after)
        held = [got["data"].tolist() for got in outputs]
        assert held == [[3, 4], [7], [11, 12], [19]]

    def test_refusals(self):
        """Without a length, and where no stretch holds a whole window."""
        merge = lambda **options: RUST.spool(  # noqa: E731
            [_trace(50, 120)], [], after=[("merge", "time", {"align": True} | options)]
        )
        with pytest.raises(
            dasrust.exceptions.ParameterError, match="align are of windows"
        ):
            merge()
        assert merge(length=0.7)[0] == 1
        with pytest.raises(dasrust.exceptions.ChunkError, match="align") as said:
            merge(length=1.0)
        assert "1.0 s" in str(said.value)
        assert merge(length=1.0, keep_partial=True)[0] == 2


def _beside(patch, **coords):
    """The patch with coordinates along `channel`, text or numbers."""
    coords = {name: ("channel", np.array(x)) for name, x in coords.items()}
    return patch.update_coords(**coords)


@pytest.mark.filterwarnings("ignore:Merging along")
@pytest.mark.parametrize("conflict", ["raise", "drop", "keep_first"])
class TestConflict:
    """Members that disagree, settled by each policy as Python settles them."""

    def test_attrs(self, conflict):
        """Attrs that differ, are missing in one, or hold their default."""
        patches = [
            _trace(0, 10, gain=1.0, shot="1", mode="a"),
            _trace(10, 10, gain=2.0, shot="1"),
            _trace(20, 10, gain=2.0, shot="1", mode=""),
            # a stretch of its own, whose members agree
            _trace(40, 10, gain=3.0),
            _trace(50, 10, gain=3.0),
        ]
        outputs = _assert_options(patches, conflict=conflict)
        assert len(outputs) == (0 if conflict == "raise" else 2)
        _assert_options(patches[::-1], conflict=conflict)

    def test_kind_attrs(self, conflict):
        """Members of two tags stay apart whatever the policy, and join under
        a group that does not name the tag.
        """
        patches = [_trace(0, 10, tag="a", shot="1"), _trace(10, 10, tag="b", shot="1")]
        assert len(_assert_options(patches, conflict=conflict)) == 2
        outputs = _assert_options(patches, conflict=conflict, group=["shot"])
        assert len(outputs) == (0 if conflict == "raise" else 1)

    def test_coordinates(self, conflict):
        """Coordinates off the dimension that differ, or that a member lacks
        or holds elsewhere.
        """
        a, b = _trace(0, 10), _trace(10, 10)
        for one, two in (
            (_beside(a, lat=[1.0]), _beside(b, lat=[2.0])),
            (_beside(a, site=["x"]), _beside(b, site=["y"])),
            (_beside(a, lat=[1.0]), b),
            (a, _beside(b, lat=[1.0])),
            (
                _beside(a, lat=[1.0]),
                b.update_coords(lat=("time", np.arange(10.0))),
            ),
            (_seed("IU.ANMO.00.BHZ", 0, 10), _seed("IU.COLA.00.BHZ", 10, 10)),
        ):
            _assert_options([one, two], conflict=conflict)
            _assert_options([two, one], conflict=conflict)

    def test_dimensions(self, conflict):
        """Patches are joined where a selection by a rider leaves the same
        channels in each, and stay apart under every policy where it leaves
        others.
        """
        for second, count in ([1, 1, 0, 0], 1), ([1, 0, 1, 1], 2):
            patches = [
                _beside(_channels(0, 4), lat=[1, 1, 0, 2]),
                _beside(_channels(0, 4), lat=second),
            ]
            later = patches[1].get_coord("time").values + np.timedelta64(100, "ms")
            patches[1] = patches[1].update_coords(time=later)
            spool = dasrust.spool(patches).select(lat=(1, 1))
            python = list(spool.chunk(time=None, conflict=conflict))
            after = [("merge", "time", {"conflict": conflict})]
            _, rust, _ = RUST.spool(patches, [({"lat": (1, 1)}, False)], after=after)
            assert len(python) == len(rust) == count
            for ours, theirs in zip(rust, python, strict=True):
                _assert_same(ours, theirs)

    def test_cell_edges(self, conflict):
        """The edges of a dimension's cells go with its grid, but one edge
        alone is a coordinate like another.
        """
        patches = []
        for start in (0.0, 1.0):
            patch = _floats(start, 4)
            time = patch.get_coord("time").values
            edges = {"time_start": ("time", time), "time_stop": ("time", time + 0.2)}
            patches.append(patch.update_coords(**edges))
        _assert_options(patches, conflict=conflict)
        patches[1] = patches[1].drop_coords("time_stop")
        _assert_options(patches, conflict=conflict)
        _assert_options(patches[::-1], conflict=conflict)

    def test_rows(self, conflict):
        """The merged spool's rows hold the attrs its patches do, for a
        selection, and merge again.
        """
        patches = [
            _trace(0, 10, gain=1.0, shot="1"),
            _trace(10, 10, gain=2.0, shot="1"),
            _trace(30, 10, gain=2.0, shot="1"),
        ]
        options = {"conflict": conflict}
        for step in (
            ("select", {"gain": 1.0}),
            ("select", {"gain": 2.0}),
            ("select", {"shot": "1"}),
            ("merge", "time", options),
        ):
            spool, refused = _outcome(
                lambda: dasrust.spool(patches).chunk(time=None, **options)
            )
            if refused is None:
                again = step[0] == "merge"
                spool, refused = _outcome(
                    lambda: (
                        spool.chunk(time=None, **options)
                        if again
                        else spool.select(**step[1])
                    )
                )
            after = [("merge", "time", options), step]
            rust, declined = _outcome(lambda: RUST.spool(patches, [], after=after)[1])
            if refused is not None or declined is not None:
                assert type(declined) is type(refused), (refused, declined)
                continue
            assert len(rust) == len(spool)
            for got, patch in zip(rust, spool, strict=True):
                _assert_same(got, patch)

    def test_units_of_the_data(self, conflict):
        """Data in two units, which Python converts under a policy that does
        not raise, are declined, and so are members that state none, which it
        gives the others'.
        """
        speed = _trace(0, 10, data_units="m/s")
        same = _trace(10, 10, data_units="m/s", gain=1.0)
        finer = _trace(10, 10, data_units="mm/s")
        none = _trace(10, 10)
        _assert_options([speed, same], conflict=conflict)
        if conflict == "raise":
            _assert_options([speed, finer])
            _assert_options([speed, none])
            return
        after = [("merge", "time", {"conflict": conflict})]
        with pytest.raises(ValueError, match="would be converted"):
            RUST.spool([speed, finer], [], after=after)
        with pytest.raises(ValueError, match="unlike data units, or some none"):
            RUST.spool([speed, none], [], after=after)
        # a coordinate named so hides the units from the planner
        hidden = [_beside(p, data=[2.0]) for p in (speed, finer)]
        with pytest.raises(ValueError, match="unlike data units, or some none"):
            RUST.spool(hidden, [], after=after)


class TestConfig:
    """The config a merge plans with is dascore's default."""

    def test_defaults(self):
        """`patch_kind_attrs`, `sampling_group_tolerance` and `max_shift`."""
        config = dasrust.get_config()
        stated = (
            list(config.patch_kind_attrs),
            config.sampling_group_tolerance,
            config.max_shift,
        )
        assert RUST.merge_defaults() == stated


def _aux(patch, text=False):
    """The patch with a coordinate `aux` along time, of numbers or of text."""
    numbers = np.arange(patch.shape[-1]) * 1.0
    return patch.update_coords(aux=("time", numbers.astype(str) if text else numbers))


# One group's patches beside one of another that dascore lets decide how they
# merge: by its rate, a dimension of the name of a coordinate of theirs, a
# coordinate that is text in it and numbers in theirs, or its units.
BESIDE = {
    "rate": ([_floats(0, 10, 0.1), _floats(1, 10, 0.104)], _floats(5, 10, 0.098)),
    "dimension": (
        [
            _trace(k, 10).update_coords(depth=("time", np.arange(k, k + 10)))
            for k in (0, 10)
        ],
        _trace(50, 10).rename_coords(channel="depth"),
    ),
    "coordinate": (
        [_aux(_trace(0, 10)), _trace(200, 10), _aux(_trace(400, 10))],
        _aux(_trace(600, 10), text=True),
    ),
    "units": ([_along(0, 10, "m"), _along(10, 10, "m")], _along(1000, 10, "km")),
}


# What a merge refuses that dascore words by the arguments of `chunk`: the
# options, what the Rust API says, and options that it names as a way out.
SHORTER = (
    "Use a shorter length, a larger tolerance to join stretches across their gaps, or "
    "keep_partial to keep parts of windows."
)
# two stations at the same times
APART = [_trace(0, 10, tag=tag, data_units="m/s") for tag in "AB"]
# the patches and options, what is said, and what each way out gives
REFUSED = {
    "conflict": (
        [*APART, _trace(10, 10, tag="A", data_units="m/s", gain=2.0)],
        {},
        "Cannot merge patches that hold conflicting values of 'gain'. Group by "
        "['tag', 'gain'] to merge those of each value apart, or merge under the "
        'conflict policy "drop" or "keep_first" to join them.',
        [({"group": ["tag", "gain"]}, 3), ({"conflict": "drop"}, 2)],
    ),
    "conflict of names given": (
        APART,
        {"group": ["data_units"]},
        "Cannot merge patches that hold conflicting values of 'tag'. Group by "
        "['data_units', 'tag'] to merge those of each value apart, or merge under the "
        'conflict policy "drop" or "keep_first" to join them.',
        [({"group": ["data_units", "tag"]}, 2)],
    ),
    "units": (
        [*APART, _trace(10, 10, tag="A"), _trace(20, 10, tag="A", data_units="Pa")],
        {},
        "Cannot merge patches whose data are in different units: 'm / s', none, 'Pa'. "
        "Give them one unit, or group by ['tag', 'data_units'] to merge those of each "
        "unit apart.",
        [({"group": ["tag", "data_units"]}, 4)],
    ),
    "dimension": (
        [_trace(0, 10), _along(0, 5, "m")],
        {},
        "Cannot merge along 'time' patches that lack this dimension (1 of them). Set "
        'on_missing_dim to "drop" to leave them out.',
        [({"on_missing_dim": "drop"}, 1)],
    ),
    "length": (
        [_trace(0, 10), _trace(50, 20)],
        {"length": 1.0},
        "No stretch of patches along 'time' is as long as a window of 1.0 s. "
        + SHORTER,
        [({"keep_partial": True}, 2)],
    ),
    "align": (
        [_trace(50, 120)],
        {"length": 1.0, "align": True},
        "No stretch of patches along 'time' holds a whole window of 1.0 s that starts "
        "at a multiple of the windows' distance (align). " + SHORTER,
        [({"length": 0.5}, 2)],
    ),
    "overlap": (
        [_trace(0, 100)],
        {"length": 0.1, "overlap": 0.1},
        "The overlap of windows must be less than their length.",
        [({"overlap": 0.05}, 19)],
    ),
}


class TestDeviations:
    """Merges dascore makes that the Rust API declines or makes otherwise,
    each logged in `docs/deviations.md`.
    """

    @pytest.mark.parametrize("case", BESIDE)
    def test_a_group_merges_as_it_does_alone(self, case):
        """A patch of another group changes nothing of how others merge, nor
        their order, nor its own units; in dascore it does (DASDAE/dascore#1870).
        """
        own, other = BESIDE[case]
        dim, patches = own[0].dims[-1], [*own, other.update_attrs(tag="other")]
        alone = [*_python(own, dim), patches[-1]]
        for got, patch in zip(_rust(patches, dim), alone, strict=True):
            _assert_same(got, patch)
        coords = [p.get_coord(dim) for p in _python(patches, dim)]
        found = [(c.min(), c.units, len(c)) for c in coords]
        coords = [p.get_coord(dim) for p in alone]
        assert found != [(c.min(), c.units, len(c)) for c in coords]

    @pytest.mark.parametrize("stepped", [0, 1])
    def test_the_step_of_one_label_parts_nothing(self, stepped):
        """Members that hold one label of another dimension, one as a range,
        which states a step, and one alone, join; in dascore they stay apart
        (DASDAE/dascore#1861).
        """
        lone = dasrust.get_coord(start=0, step=1, shape=(2,))[:1]
        patches = [_trace(0, 10), _trace(10, 10)]
        apart = [*patches]
        apart[stepped] = apart[stepped].update_coords(channel=lone)
        assert len(_python(apart)) == 2
        (out,) = _rust(apart)
        (joined,) = _python(patches)
        np.testing.assert_array_equal(out["data"], joined.data)
        assert out["coords"]["time"]["data_id"] == joined.get_coord("time").data_id
        first = apart[0].get_coord("channel")
        assert out["coords"]["channel"]["data_id"] == first.data_id

    @pytest.mark.parametrize("second", [8, 12])
    def test_float32_labels_in_the_millions(self, second):
        """Labels 1 m apart, which float32 holds to 0.5 m there. dascore allows
        them four units in the last place, two steps: samples that both patches
        hold come out twice, and a gap of two samples is closed.
        """

        def merged(merge, dtype):
            starts = (5_000_000, 5_000_000 + second)
            held = [np.arange(start, start + 10.0) for start in starts]
            return merge([_floats_at(labels, dtype) for labels in held], "x")

        wanted = [patch.data for patch in merged(_python, "f8")]
        assert [len(data) for data in wanted] == ([18] if second == 8 else [10, 10])
        (python,) = merged(_python, "f4")
        assert np.abs(python.get_array("x") - python.data).max() == 2
        rust = merged(_rust, "f4")
        for got, data in zip(rust, wanted, strict=True):
            np.testing.assert_array_equal(got["data"], data)
            np.testing.assert_array_equal(got["coords"]["x"]["values"], data)

    @pytest.mark.parametrize("case", list(REFUSED))
    def test_a_refusal_names_the_options(self, case):
        """What dascore advises by the arguments of `chunk` the Rust API says by
        the options of a merge, and each way out that it names is one.
        """
        patches, options, said, ways = REFUSED[case]
        merge = lambda **given: RUST.spool(  # noqa: E731
            patches, [], after=[("merge", "time", options | given)]
        )
        _, refused = _outcome(merge)
        assert str(refused) == said
        if "align" not in options:
            asked = {name: x for name, x in options.items() if name != "length"}
            length = options.get("length")
            _, python = _outcome(
                lambda: dasrust.spool(patches).chunk(time=length, **asked)
            )
            assert type(python) is type(refused)
        assert [merge(**way)[0] for way, _ in ways] == [count for _, count in ways]

    def test_a_conflict_is_refused_beside_another_group(self):
        """Members that disagree are refused, which another group's patch
        hides in dascore (DASDAE/dascore#1870).
        """
        own = [_aux(_trace(0, 10)), _trace(10, 10), _aux(_trace(20, 10))]
        _assert_refused(own, CoordMergeError)
        patches = [*own, _aux(_trace(600, 10, tag="other"), text=True)]
        assert len(_python(patches)) == 4
        with pytest.raises(CoordMergeError, match="aux_min"):
            _rust(patches)

    @HISTORIES
    @pytest.mark.parametrize("units", [("m", "ft"), ("ft", "m"), ("km", "m")])
    def test_units_needing_conversion_are_declined(self, units):
        """A member in other units than its output's is declined, which
        dascore converts.
        """
        patches = [_along(0, 5, units[0]), _along(5, 5, units[1])]
        _assert_declined(patches, "several units", "distance")

    @HISTORIES
    def test_units_the_core_leaves_to_pint_are_declined(self):
        """Offset units, which the core's table leaves to pint, are
        declined when planning.
        """
        patches = [_along(0, 5, "degC"), _along(5, 5, "K")]
        _assert_declined(patches, "which this crate cannot read", "distance")

    def test_members_of_several_dtypes_are_declined(self):
        """float32 beside float64 is declined, which dascore promotes."""
        patches = [_trace(0, 10), _trace(10, 10, dtype="f8")]
        _assert_declined(patches, "would be promoted")

    def test_a_declined_output_is_named(self):
        """The output declined is named by its first member's codes and
        data id, so a caller can tell which station's it is.
        """
        patches = [
            _seed("IU.S1.00.BHZ", 0, 10),
            _seed("IU.S1.00.BHZ", 10, 10, dtype="f8"),
        ]
        named = f"output of IU.S1.00.BHZ, data id {patches[0].attrs.data_id!r}"
        _assert_declined(patches, named.replace("'", '"'))

    def test_coordinates_keep_the_first_members_order(self):
        """The output's coordinates are in its first member's order."""
        patches = [_seed("IU.S1.00.BHZ", 0, 10), _seed("IU.S1.00.BHZ", 10, 10)]
        (out,) = _rust(patches)
        assert list(out["coords"]) == list(patches[0].coords.coord_map)

    def test_a_member_of_no_data_id_makes_none(self):
        """A member naming no data leaves the output naming none."""
        patches = [_trace(0, 10).update_attrs(data_id=""), _trace(10, 10)]
        (python,) = _python(patches)
        assert python.attrs.data_id
        (out,) = _rust(patches)
        assert out["attrs"]["data_id"] == ""

    def test_a_dropped_attr_of_a_class_has_no_default(self):
        """An attr of a model's own, left out by `drop`, is at its default in
        Python, whose models hold every field; a Rust patch holds no model.
        """

        class Gained(dascore.PatchAttrs):
            gain: float = 1.0

        patches = [_trace(10 * k, 10).new(attrs=Gained(gain=k + 2.0)) for k in range(2)]
        (python,) = dasrust.spool(patches).chunk(time=None, conflict="drop")
        assert python.attrs.gain == 1.0
        after = [("merge", "time", {"conflict": "drop"})]
        (rust,) = RUST.spool(patches, [], after=after)[1]
        assert "gain" not in rust["attrs"]

    def test_settled_coordinates_do_not_warn(self):
        """A coordinate left out by a policy is left out with no warning."""
        a, b = (_trace(10 * k, 10) for k in range(2))
        patches = [_beside(a, lat=[1.0]), _beside(b, lat=[2.0])]
        with pytest.warns(UserWarning, match="Merging along"):
            list(dasrust.spool(patches).chunk(time=None, conflict="drop"))
        after = [("merge", "time", {"conflict": "drop"})]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            (merged,) = RUST.spool(patches, [], after=after)[1]
        assert "lat" not in merged["coords"]

    def test_differing_histories_merge_without_a_warning(self):
        """Differing histories merge with no warning."""
        patches = [_trace(0, 10, history=("a",)), _trace(10, 10, history=("b",))]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _rust(patches)
