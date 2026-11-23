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
from dascore.units import get_quantity
from dascore.utils.downloader import fetch
from pydantic_core import ValidationError

import daso3
from boundary import assert_same, both, run, take_ledger
from core.spool_cases import build_patch, spool_case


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
        before = daso3.set_integer_wrapping(True)
        try:
            made = run(_int8_overflow, daso3)
        finally:
            daso3.set_integer_wrapping(before)
        assert isinstance(made.error, ValidationError) and not made.warnings
        assert "exceeds the int8 range" in str(made.error)
        take_ledger()
        both(_int8_overflow)
        counted = take_ledger()
        assert counted == {
            "RuntimeWarning": 1,
            "ValidationError input": 1,
            "integer overflow": 1,
        }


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


class TestSpoolSelection:
    """Selections replayed onto a spool's rows where daso3 differs."""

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
    """A DASDAE file."""
    path = tmp_path / "x.h5"
    dascore.write(dascore.get_example_patch(), path, "DASDAE")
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

    def test_dashdf5_dim_map_order(self):
        """A DASHDF5 manager's dim map iterates in its coordinates' order."""
        path = fetch("PoroTomo_iDAS_1.h5")
        expected, actual = (lib.read(path)[0].coords for lib in (dascore, daso3))
        assert list(expected.dim_map) == ["time", "trace", "channel", "x", "y", "z"]
        assert list(actual.dim_map) == list(actual.coord_map)
        assert dict(expected.dim_map) == dict(actual.dim_map)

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

    def test_attrs_keep_their_kind(self):
        """An attr no selected row states keeps its kind's dtype, where
        dascore's falls back to objects.
        """
        theirs = _twelve(dascore)[:2].get_contents()
        mine = _twelve(daso3)[:2].get_contents()
        assert theirs["gain"].dtype == object and theirs["station"].dtype == object
        assert mine["gain"].dtype == np.float64 and mine["gain"].isna().all()
        assert str(mine["station"].dtype) == "str"


class TestPlanAccidents:
    """Re-planned members load as the plain path loads them."""

    def test_rider_of_a_replanned_dimension(self):
        """A rider of time, re-chunked along time after a concatenation,
        states the step its windows leave it, where dascore keeps the
        untrimmed rider's.
        """

        def replanned(dc):
            concat = (
                dascore.core.coords.concat_coords if dc is dascore else dc.concat_coords
            )
            runs = [dc.get_coord(data=np.arange(4.0) + x) for x in (0, 10.5)]
            coords = {"time": concat(*runs), "label": ("time", np.arange(8.0) * 2)}
            patch = dc.Patch(data=np.arange(8.0), coords=coords, dims=("time",))
            spool = dc.spool([patch]).concatenate(time=None)
            return spool.chunk(time=2, keep_partial=True)

        theirs, mine = replanned(dascore), replanned(daso3)
        assert (theirs.get_contents()["label_step"] == 2.0).all()
        assert mine.get_contents()["label_step"].isna().all()
        both(lambda dc: list(replanned(dc)))

    def test_samples_of_labels_beside_runs(self):
        """A sample selection of a chunk's outputs, where time holds
        irregular labels beside a grid in runs, selects each output's
        samples, where dascore raises AttributeError.
        """
        specs = spool_case(631)["patches"][:2]

        def selected(dc):
            spool = dc.spool([build_patch(dc, x) for x in specs])
            chunked = spool.chunk(time=get_quantity("2 ms"), keep_partial=True)
            return chunked, chunked.select(time=(-2, None), samples=True)

        with pytest.raises(AttributeError):
            selected(dascore)[1].get_contents()
        chunked, mine = selected(daso3)
        each = [p.select(time=(-2, None), samples=True) for p in chunked]
        assert_same(run(lambda: each), run(lambda: list(mine)))


class TestPlanSamples:
    """A plan row's sample range restated on its untrimmed coordinate."""

    def test_at_the_dtype_edge(self):
        """An int8 coordinate ending at 127: dascore's rebuild wraps and
        refuses; daso3's selects.
        """

        def selected(dc):
            x = np.array([125, 126, 127], dtype="int8")
            p = dc.Patch(data=np.zeros(3), coords={"x": x}, dims=("x",))
            return dc.spool([p]).chunk(x=None).select(x=(0, 2), samples=True)[0]

        with pytest.raises(dascore.exceptions.CoordError):
            selected(dascore)
        assert selected(daso3).get_array("x").tolist() == [125, 126]


class TestGlobs:
    """Globs read labels as SQLite's GLOB does."""

    @pytest.mark.parametrize(
        ("label", "pattern", "matched"),
        [("a\x00b", "a*b", False), ("\ud800", "\ufffd*", True)],
        ids=["nul", "surrogate"],
    )
    def test_labels_read_as_sqlite_reads_them(self, label, pattern, matched):
        """A NUL ends a label, and a lone surrogate reads as U+FFFD."""
        data = np.array([label, "c"])
        for dc, want in ((daso3, matched), (dascore, not matched)):
            _, indexer = dc.get_coord(data=data).select(pattern)
            assert bool(np.asarray(indexer)[0]) is want, dc.__name__


def _shifted_past_int8(dc):
    """int8 labels moved past int8 by `update(min=...)`."""
    coord = dc.core.get_coord(data=np.array([1, 5, 120], np.int8))
    return coord.update(min=np.int8(100)).values


class TestIntegerOverflow:
    """Integer overflow raises where numpy wraps."""

    def test_refused_where_numpy_wraps(self):
        """The labels wrap in dascore; daso3 refuses, naming the opt-out, and
        wraps alike inside it.
        """
        with pytest.raises(OverflowError, match=r"daso3.integer_wrapping\(\)"):
            _shifted_past_int8(daso3)
        assert _shifted_past_int8(dascore)[-1] < 0
        with daso3.integer_wrapping():
            wrapped = _shifted_past_int8(daso3)
        np.testing.assert_array_equal(wrapped, _shifted_past_int8(dascore))
        with pytest.raises(OverflowError):
            _shifted_past_int8(daso3)

    def test_setting_for_the_process(self):
        """`set_integer_wrapping` sets it until set back, giving the setting
        before; the context manager restores whatever was set.
        """
        before = daso3.set_integer_wrapping(True)
        try:
            assert not before
            with daso3.integer_wrapping(False), pytest.raises(OverflowError):
                _shifted_past_int8(daso3)
            np.testing.assert_array_equal(
                _shifted_past_int8(daso3), _shifted_past_int8(dascore)
            )
        finally:
            daso3.set_integer_wrapping(before)

    @pytest.mark.parametrize(
        "labels",
        [
            np.array([-100, 100], np.int8),
            np.array([-30_000, 30_000], np.int16),
            np.array([-(2**62), 2**62], np.int64),
        ],
    )
    def test_inferred_spacings(self, labels):
        """The spacings labels infer their grid from overflow too: refused,
        and as numpy's wrapped ones inside the opt-out.
        """
        with pytest.raises(OverflowError, match="subtract overflows"):
            daso3.get_coord(data=labels)
        both(lambda dc: dc.get_coord(data=labels))

    def test_compared_wrapping(self):
        """The comparator compares a refusal with dascore's wrap, counted."""
        take_ledger()
        both(_shifted_past_int8)
        assert take_ledger()["integer overflow"] == 1


def _stepless_durations(dc):
    """Durations no patch states a step of, selected along them."""
    times = [np.array([0, 1, 3, 4, 7]) * k for k in (1, 2)]
    patches = [
        dc.Patch(
            data=np.zeros((5, 2)),
            coords={"time": t * np.timedelta64(1, "s"), "distance": np.arange(2.0)},
            dims=("time", "distance"),
        )
        for t in times
    ]
    return dc.spool(patches).select(time=(np.timedelta64(0, "s"), None))


def _selected_text(dc):
    """A text coordinate selected and concatenated along."""
    patch = dc.Patch(
        data=np.arange(4.0), coords={"x": np.array(["a", "b", "c", "d"])}, dims=("x",)
    )
    return dc.spool([patch]).select(x=("b", "c")).concatenate(x=None)


class TestEmptiedCheck:
    """A plan after a selection drops the members it emptied, reading only
    numeric envelopes.
    """

    def test_stepless_durations(self):
        """Where no selected row states a step, dascore's check raises
        TypeError; daso3 plans the rows.
        """
        with pytest.raises(TypeError, match="abs"):
            _stepless_durations(dascore).chunk(distance=None)
        assert len(_stepless_durations(daso3).chunk(distance=None)) == 2

    def test_text_labels(self):
        """Where a selected coordinate holds text, dascore's check raises
        TypeError; daso3 plans as dascore did before it, the member raising
        CoordError as it loads.
        """
        with pytest.raises(TypeError):
            _selected_text(dascore).concatenate(x=None)
        planned = _selected_text(daso3).concatenate(x=None)
        with pytest.raises(dascore.exceptions.CoordError):
            list(planned)


class TestCalendarDurations:
    """Durations in years or months meet only each other."""

    @pytest.mark.parametrize("unit", ["Y", "M"])
    def test_selected_by_fixed_durations(self, unit):
        """Selected by durations of a fixed unit: dascore searches their
        ticks unconverted and selects nothing; daso3 raises numpy's
        TypeError, as comparing them does.
        """
        labels = np.arange(5).astype(f"m8[{unit}]")
        bound = np.timedelta64(400, "D").astype("m8[ns]")
        _, index = dascore.get_coord(data=labels).select((bound, None))
        assert index == slice(0, 0)
        with pytest.raises(TypeError, match="incompatible nonlinear base time units"):
            daso3.get_coord(data=labels).select((bound, None))


def _two_time_kinds(dc):
    """Patches along distance, timed in absolute times beside numbers."""
    second = np.timedelta64(1, "s")
    dates = np.datetime64("2024-01-01") + np.arange(5) * second
    times = [dates, np.arange(5.0), dates + 10 * second]
    patches = [
        dc.Patch(
            data=np.zeros((2, 5)),
            coords={"time": t, "distance": np.arange(2.0) + 2 * k},
            dims=("distance", "time"),
        )
        for k, t in enumerate(times)
    ]
    return dc.spool(patches)


class TestPlanningKinds:
    """A plan parts its rows by its own dimension's kind alone."""

    def test_along_another_dimension(self):
        """Along distance, dascore plans each kind of time apart and gives
        their outputs kind by kind; daso3 plans the rows together.
        """
        theirs = _two_time_kinds(dascore).chunk(distance=None).get_contents()
        mine = _two_time_kinds(daso3).chunk(distance=None).get_contents()
        assert theirs["distance_min"].tolist() == [0.0, 4.0, 2.0]
        assert mine["distance_min"].tolist() == [0.0, 2.0, 4.0]
        both(lambda dc: list(_two_time_kinds(dc).chunk(time=None)))


def _metres_and_feet(dc):
    """Ten channels in metres, then ten in feet a step on."""
    coords = {"distance": np.arange(10.0), "time": np.arange(3.0)}
    metres = dc.Patch(data=np.zeros((10, 3)), coords=coords, dims=("distance", "time"))
    feet = metres.update_coords(distance=(np.arange(10.0) + 10) * 3.28084)
    patches = [metres.set_units(distance="m"), feet.set_units(distance="ft")]
    return dc.spool(patches)


def _segments(dc):
    """A patch whose time holds two runs."""
    concat = dascore.core.coords.concat_coords if dc is dascore else dc.concat_coords
    time = concat(*(dc.get_coord(data=np.arange(5.0) + x) for x in (0, 10.5)))
    return dc.spool(
        [dc.Patch(data=np.arange(10.0), coords={"time": time}, dims=("time",))]
    )


def _labels(spool, dim):
    return [p.get_array(dim).tolist() for p in spool]


class TestThirdChunks:
    """A re-chunk of a re-chunk counts its members from their sources' grids
    as the plan before restated them.
    """

    def test_metres_beside_feet(self):
        """A third chunk of metres beside feet: dascore keeps every sample,
        daso3 drops two.
        """

        def chunked(dc):
            spool = _metres_and_feet(dc).chunk(distance=3, keep_partial=True)
            return spool.chunk(distance=2, keep_partial=True).chunk(distance=None)

        assert len(_labels(chunked(dascore), "distance")[0]) == 20
        assert len(_labels(chunked(daso3), "distance")[0]) == 18

    def test_across_segments(self):
        """A third chunk of a coordinate with two runs: dascore keeps the
        later run's samples, daso3 keeps three of five.
        """

        def chunked(dc):
            spool = _segments(dc).chunk(time=3, keep_partial=True)
            return spool.chunk(time=2, keep_partial=True).chunk(time=None)

        assert len(_labels(chunked(dascore), "time")[1]) == 5
        assert len(_labels(chunked(daso3), "time")[1]) == 3
