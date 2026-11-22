"""The deliberate differences from dascore listed in docs/deviations.md."""

import gc
import os
import subprocess
import sys
import warnings
from fractions import Fraction
from types import SimpleNamespace

import dascore
import numpy as np
import pytest
from pydantic_core import ValidationError

import daso3
from boundary import assert_same, both, run, take_ledger


class TestEmpty:
    """empty() of a 0-d coordinate."""

    def test_scalar_coord_empties_to_a_blank(self):
        """A 0-d blank, where dascore keeps an uninitialized label."""
        coord = daso3.core.get_coord(data=np.array(5.0))
        out = coord.empty()
        assert out._partial and out.shape == () and out.dtype == np.float64


class TestManager:
    """Coordinate managers."""

    def test_blank_keeps_its_fraction_step(self):
        """Where dascore's step reads back as text, daso3's stays a Fraction."""

        def step(dc):
            blank = dc.core.get_coord(step=Fraction(1, 1024), shape=(101,))
            return dc.get_coord_manager({"time": blank}, dims=("time",))["time"].step

        assert step(dascore) == "1/1024"
        assert step(daso3) == Fraction(1, 1024)

    def test_unknown_private_says_so(self):
        """A private name the manager lacks is named a dascore private."""
        cm = daso3.get_coord_manager({"x": np.arange(3)}, dims=("x",))
        with pytest.raises(AttributeError, match="dascore private `_nope` is not"):
            cm._nope
        held = cm.update(_extra=("x", np.ones(3)))
        assert held._extra is held.coord_map["_extra"]


def _snap_by_time(dc):
    """An int coordinate snapped by a time step, which numpy refuses."""
    coord = dc.core.get_coord(data=np.array([0, 1, 3]))
    return coord.snap(step=np.timedelta64(1, "s"))


def _int8_overflow(dc):
    """An int8 grid running past int8, which dascore's validator refuses."""
    return dc.core.get_coord(start=np.int8(100), step=np.int8(100), shape=(3,))


class TestIncidental:
    """Incidental exceptions match by class of failure."""

    def test_numpy_refusal_is_a_builtin_type_error(self):
        """Where dascore raises numpy's TypeError subclass, daso3 raises TypeError."""
        with pytest.raises(TypeError) as info:
            _snap_by_time(daso3)
        assert type(info.value) is TypeError
        both(_snap_by_time)

    def test_no_numpy_warnings_or_validator_input(self):
        """Where dascore warns of overflow and shows its input, daso3 does neither."""
        made = run(_int8_overflow, daso3)
        assert isinstance(made.error, ValidationError) and not made.warnings
        assert "exceeds the int8 range" in str(made.error)
        take_ledger()
        both(_int8_overflow)
        assert take_ledger() == {"RuntimeWarning": 1, "ValidationError input": 1}


def _report(path, on_error="warn"):
    """
    What an update of a directory says, through each library: the class of
    its error, its result, and its warnings but the ResourceWarnings of the
    listings dascore's walk leaves open when it raises.
    """
    out = {}
    for dc in (dascore, daso3):
        made = run(lambda d: len(d.spool(path).update(on_error=on_error)), dc)
        said = tuple(w for w in made.warnings if w[0] is not ResourceWarning)
        error = made.error and (type(made.error), str(made.error))
        out[dc.__name__] = SimpleNamespace(error=error, value=made.value, warnings=said)
        (path / ".dascore_index.sqlite3").unlink()
        # the listings an error held close here, not in a later test's capture
        del made
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gc.collect()
    return out


@pytest.fixture
def walked(tmp_path):
    """A directory of one fiber file."""
    dascore.write(dascore.get_example_patch(), tmp_path / "sub" / "a.h5", "DASDAE")
    return tmp_path


class TestWalk:
    """The walk reports what dascore's raises on."""

    def test_symlink_loop(self, walked):
        """A link to an ancestor is reported, where dascore raises ELOOP."""
        (walked / "sub" / "up").symlink_to(walked / "sub")
        out = _report(walked)
        assert issubclass(out["dascore"].error[0], OSError)
        assert out["daso3"].value == 1
        assert out["daso3"].warnings[0][1].startswith("Symlink loop; skipping ")

    def test_link_to_itself(self, walked):
        """A link resolving to itself is reported too, or raised on asking."""
        (walked / "sub" / "me").symlink_to(walked / "sub" / "me")
        out = _report(walked, on_error="raise")
        assert out["daso3"].error[0] is dascore.exceptions.ScanError
        assert "Symlink loop" in out["daso3"].error[1]

    def test_name_not_utf8(self, walked):
        """A name an index cannot store is reported, not written and failed."""
        name = os.fsencode(walked / "sub") + b"/bad\xff.h5"
        with open(name, "wb") as file:
            file.write(b"x")
        out = _report(walked)
        assert out["dascore"].error[0] is UnicodeEncodeError
        assert out["daso3"].value == 1
        assert (
            out["daso3"].warnings[0][1].startswith("Name is not valid UTF-8; skipping ")
        )

    def test_folder_without_search_permission(self, walked):
        """Its files are reported, where dascore raises PermissionError."""
        locked = walked / "locked"
        locked.mkdir()
        (locked / "f.h5").write_bytes(b"x")
        locked.chmod(0o444)
        try:
            out = _report(walked)
        finally:
            locked.chmod(0o755)
        assert out["dascore"].error[0] is PermissionError
        assert out["daso3"].value == 1
        assert out["daso3"].warnings[0][1].startswith("Permission denied; skipping ")

    def test_link_through_a_file(self, walked):
        """A link through a file is a dangling link; the folder's files stay."""
        (walked / "sub" / "through.h5").symlink_to(walked / "sub" / "a.h5" / "x")
        out = _report(walked)
        assert out["daso3"].value == 1 and not out["daso3"].warnings
        assert out["dascore"].value <= 1


def _times(dc, *times):
    """One patch of zeros along `time` per set of labels."""
    return [
        dc.Patch(data=np.zeros(len(t)), coords={"time": t}, dims=("time",))
        for t in times
    ]


DURATIONS = np.arange(5) * np.timedelta64(1, "s")
SECONDS = np.arange(5.0)
ENDS = ["time_min", "time_max", "data_size"]


def _each_alone(patches, **select):
    """The rows dascore gives each patch in a spool of its own."""
    rows = []
    for patch in patches:
        frame = dascore.spool([patch]).select(**select).get_contents()
        rows += frame[ENDS].to_dict("records")
    return rows


class TestSpoolSelection:
    """Selections replayed per row where dascore's frame mixes them."""

    @pytest.mark.parametrize(
        "times",
        [
            (DURATIONS, SECONDS),
            # durations running down state an exact grid, which floats do not
            (np.arange(4, -1, -1) * np.timedelta64(1, "ns"), SECONDS[::-1]),
        ],
    )
    def test_samples_count_each_family(self, times):
        """A sample range over durations and numbers counts each in its own."""
        select = {"time": (1, None), "samples": True}
        mixed = dascore.spool(_times(dascore, *times)).select(**select)
        with pytest.raises(TypeError, match="not 'Timedelta'"):
            mixed.get_contents()
        out = daso3.spool(_times(daso3, *times)).select(**select)
        rows = out.get_contents()[ENDS].to_dict("records")
        assert rows == _each_alone(_times(dascore, *times), **select)

    @pytest.mark.parametrize("offset", [1, np.inf])
    def test_relative_offsets_resolve_per_family(self, offset):
        """A relative offset resolves on durations beside numbers, inf as open."""
        select = {"time": (offset, None), "relative": True}
        mixed = dascore.spool(_times(dascore, DURATIONS, SECONDS)).select(**select)
        alone = _each_alone(_times(dascore, DURATIONS, SECONDS), **select)
        assert mixed.get_contents()[ENDS].to_dict("records")[0] != alone[0]
        out = daso3.spool(_times(daso3, DURATIONS, SECONDS)).select(**select)
        rows = out.get_contents()[ENDS].to_dict("records")
        assert [str(x) for x in rows] == [str(x) for x in alone]

    def test_rider_rounding_per_row(self):
        """An integer rider's ends are its labels beside a float rider."""

        def patches(dc):
            riders = [np.arange(5) * 10, np.arange(5) * 0.25 + 1.0]
            coords = [{"x": np.arange(5), "y": ("x", y)} for y in riders]
            return [dc.Patch(data=np.zeros(5), coords=c, dims=("x",)) for c in coords]

        def ends(dc, spool):
            return spool.select(x=(1, 2)).get_contents()[["y_min", "y_max"]].values

        alone = [ends(dascore, dascore.spool([p]))[0] for p in patches(dascore)]
        mixed = ends(dascore, dascore.spool(patches(dascore)))
        assert mixed[0].tolist() != alone[0].tolist()
        out = ends(daso3, daso3.spool(patches(daso3)))
        assert out.tolist() == np.array(alone).tolist()

    def test_float32_envelopes_present_as_float64(self):
        """After a relative selection, float32 envelopes present as float64."""

        def contents(dc):
            x = np.arange(5, dtype=np.float32) * np.float32(0.1)
            patch = dc.Patch(data=np.zeros(5), coords={"x": x}, dims=("x",))
            return dc.spool([patch]).select(x=(0.1, None), relative=True).get_contents()

        expected, out = contents(dascore), contents(daso3)
        assert expected["x_min"].dtype == np.float32
        assert out["x_min"].dtype == np.float64
        assert out["x_min"].tolist() == expected["x_min"].astype("float64").tolist()

    def test_sample_selector_error_at_load(self):
        """A non-integer sample range raises when a patch loads, not at len."""

        def spool(dc):
            patch = dc.Patch(data=np.zeros(5), coords={"x": np.arange(5)}, dims=("x",))
            selected = dc.spool([patch]).select(x=(0.5, 2), samples=True)
            return selected.select(x=(0, None), relative=True)

        with pytest.raises(dascore.exceptions.ParameterError):
            len(spool(dascore))
        out = spool(daso3)
        assert len(out) == 1
        with pytest.raises(dascore.exceptions.ParameterError, match="integers"):
            list(out)


@pytest.fixture
def dasdae_file(tmp_path):
    """A DASDAE file, read once by dascore so its reader's default snap is
    cached from dascore's own signature.
    """
    path = tmp_path / "x.h5"
    dascore.write(dascore.get_example_patch(), path, "DASDAE")
    dascore.read(path)
    return path


class TestReaders:
    """A built-in reader is the engine's by its class and the pin."""

    def test_replaced_method_not_followed(self, dasdae_file, monkeypatch):
        """A method replaced on a built-in reader runs in dascore; daso3 reads
        natively, unless native readers are off.
        """
        io = dascore.io.core.FiberIO.manager.get_fiberio(format="DASDAE", version="2")

        def get_metadata(self, *args, **kwargs):
            raise RuntimeError("replaced")

        monkeypatch.setattr(type(io), "get_metadata", get_metadata)
        with pytest.raises(RuntimeError, match="replaced"):
            dascore.read(dasdae_file)
        assert len(daso3.read(dasdae_file)) == 1
        with daso3.native_readers(False), pytest.raises(RuntimeError):
            daso3.read(dasdae_file)

    def test_off_the_pin(self, dasdae_file):
        """With another dascore installed, daso3 warns at import and reads
        every format through dascore.
        """
        code = (
            "import warnings, dascore\n"
            "dascore.__version__ = '0.1.27'\n"
            "with warnings.catch_warnings(record=True) as caught:\n"
            "    warnings.simplefilter('always')\n"
            "    import daso3\n"
            "assert any('not the commit' in str(w.message) for w in caught)\n"
            f"daso3.read({str(dasdae_file)!r})\n"
            "assert daso3._engine.native_counts() == (0, 0)\n"
        )
        subprocess.run([sys.executable, "-c", code], check=True, timeout=120)


def _station(dc, scale=1.0):
    """Two patches along float time, their data scaled."""
    return dc.spool(
        [
            dc.Patch(
                data=np.arange(6.0) * scale,
                coords={"time": np.arange(6) * 0.1 + start},
                dims=("time",),
                attrs={"station": "S1"},
            )
            for start in (0.0, 1.0)
        ]
    )


class TestSpoolEquality:
    """Spool equality compares the data ids rows state."""

    def test_different_data_differ(self):
        """Spools over different data with equal metadata are equal in dascore
        and differ in daso3.
        """
        assert _station(dascore) == _station(dascore, 2.0)
        assert _station(daso3) != _station(daso3, 2.0)
        spool = _station(daso3)
        assert spool == daso3.spool(list(spool))
        # a patch made in memory draws its data id afresh
        assert _station(dascore) == _station(dascore)
        assert _station(daso3) != _station(daso3)

    def test_trimmed_views_compare_as_in_dascore(self):
        """A trimmed view's rows state no data ids, so two of one spool are
        equal, in both.
        """

        def compared(dc):
            spool = _station(dc)
            return spool.select(time=(0.2, 1.3)) == spool.select(time=(0.2, 1.3))

        assert both(compared).value is True


def _twelve(dc):
    """Twelve patches along x, the last stating x in metres and a station
    no other states.
    """
    patches = [
        dc.Patch(data=np.zeros(3), coords={"x": np.arange(3)}, dims=("x",))
        for _ in range(12)
    ]
    patches[-1] = patches[-1].set_units(x="m").update_attrs(station="S1", gain=2.0)
    return dc.spool(patches)


class TestContents:
    """get_contents types a column by its kind, not by the rows selected."""

    @pytest.mark.parametrize("count", [1, 3, 12])
    def test_units_are_objects(self, count):
        """A units column holds objects, None where no unit is stated, where
        dascore's dtype follows how many rows are selected.
        """
        units = _twelve(daso3)[:count].get_contents()["x_units"]
        assert units.dtype == object
        assert units.tolist() == [None] * min(count, 11) + ["m"] * (count == 12)
        expected = {1: "object", 3: "float64", 12: "str"}[count]
        assert str(_twelve(dascore)[:count].get_contents()["x_units"].dtype) == expected

    def test_attrs_keep_their_kind(self):
        """An attr no selected row states keeps its kind's dtype, where
        dascore's falls back to objects.
        """
        theirs = _twelve(dascore)[:2].get_contents()
        mine = _twelve(daso3)[:2].get_contents()
        assert theirs["gain"].dtype == object and theirs["station"].dtype == object
        assert mine["gain"].dtype == np.float64 and mine["gain"].isna().all()
        assert str(mine["station"].dtype) == "str"

    def test_envelopes_keep_their_kind(self):
        """A coordinate's envelopes beside time and distance are float64
        for numbers and objects for several kinds, from what the spool holds.
        """

        def contents(dc):
            numbers = dc.Patch(data=np.zeros(3), coords={"x": [0, 1, 2]}, dims=("x",))
            times = numbers.update_coords(x=np.timedelta64(1, "s") * np.arange(3))
            return dc.spool([numbers, times]).get_contents()

        mine = contents(daso3)
        assert mine["x_min"].dtype == object
        assert mine["x_min"].tolist() == [0.0, dascore.to_timedelta64(0)]
        numbers = daso3.spool([daso3.get_example_patch()]).get_contents()
        assert numbers["distance_min"].dtype == np.float64


def _along_time(dc, time):
    """A patch of five samples along these times."""
    return dc.Patch(data=np.zeros(5), coords={"time": time}, dims=("time",))


def _mixed(dc, durations=False):
    """Two float-time patches a gap apart, beside absolute times or
    durations.
    """
    second = np.timedelta64(1, "s")
    other = np.arange(5) * second
    if not durations:
        other = np.datetime64("2024-01-01") + other
    floats = [_along_time(dc, np.arange(5.0) + start) for start in (0.0, 10.0)]
    return dc.spool([_along_time(dc, other), *floats])


class TestPlanningFamilies:
    """chunk, get_gaps and get_coverage read each row in its own family."""

    @pytest.mark.parametrize("durations", [False, True])
    def test_chunk_plans_each_family(self, durations):
        """Where dascore raises, each family's rows chunk as a spool of their
        own would.
        """
        with pytest.raises((dascore.exceptions.ChunkError, TypeError)):
            _mixed(dascore, durations).chunk(time=None)
        mixed = _mixed(daso3, durations)
        out = list(mixed.chunk(time=None))
        alone = list(daso3.spool(list(mixed)[1:]).chunk(time=None))
        assert len(out) == 1 + len(alone)
        for mine, theirs in zip(out[1:], alone, strict=True):
            assert_same(run(lambda p=theirs: p.coords), run(lambda p=mine: p.coords))
            np.testing.assert_array_equal(mine.data, theirs.data)

    def test_reports_cover_each_family(self):
        """The float rows' gap and coverage, which dascore leaves out, as
        for those rows alone.
        """
        assert len(_mixed(dascore).get_gaps()) == 0
        gaps = _mixed(daso3).get_gaps()
        alone = daso3.spool(list(_mixed(daso3))[1:]).get_gaps()
        assert len(gaps) == 1
        assert gaps["time_min"].tolist() == alone["time_min"].tolist()
        assert len(_mixed(dascore).get_coverage()) == 1
        assert len(_mixed(daso3).get_coverage()) == 2

    def test_durations_beside_numbers_report(self):
        """Where dascore raises dascore's float() TypeError, daso3 reports."""
        with pytest.raises(TypeError, match="Timedelta"):
            _mixed(dascore, durations=True).get_gaps()
        assert len(_mixed(daso3, durations=True).get_gaps()) == 1
        assert len(_mixed(daso3, durations=True).get_coverage()) == 2


def _two_channels(dc, step=0.1):
    """Patches of two channels along float time, end to end."""
    return dc.spool(
        [
            dc.Patch(
                data=np.ones((2, 6)) * k,
                coords={"distance": [0.0, 1.0], "time": (np.arange(6) + k * 6) * step},
                dims=("distance", "time"),
            )
            for k in range(3)
        ]
    )


class TestPlanAccidents:
    """Re-planned members load as the plain path loads them."""

    def test_rechunk_keeps_the_selection(self):
        """A re-chunk of a selected memory spool keeps the selected channel,
        as a directory spool does, where dascore's loads every channel.
        """

        def channels(dc):
            spool = _two_channels(dc).select(distance=(0, 0))
            return [p.shape[0] for p in spool.chunk(time=0.3).chunk(time=None)]

        assert channels(dascore) == [2]
        assert channels(daso3) == [1]

    def test_members_cut_on_the_plan_dimension(self):
        """A member a relative selection emptied concatenates as the patch
        the spool loads does, where dascore cuts it on every dimension and
        raises.
        """

        def selected(dc):
            patch = _two_channels(dc, 2.0)[0]
            return dc.spool([patch]).select(time=(1, 1), relative=True)

        with pytest.raises(dascore.exceptions.CoordError):
            list(selected(dascore).concatenate(rank=None))
        out = [p.shape for p in selected(daso3).concatenate(rank=None)]
        loaded = daso3.spool(list(selected(daso3))).concatenate(rank=None)
        assert out == [p.shape for p in loaded] == [(2, 0, 1)]
