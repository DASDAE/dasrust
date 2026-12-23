"""The deliberate differences from dascore listed in docs/deviations.md."""

import gc
import os
import platform
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import warnings
from contextlib import closing
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import dascore
import h5py
import numpy as np
import pandas as pd
import pint
import pytest
from dascore.io.pickle.core import PickleIO
from dascore.utils.downloader import fetch
from pydantic_core import ValidationError

import dasrust
from boundary import assert_same, both, run, take_ledger
from core.spool_cases import _step, build_spool, spool_chain
from core.test_spool_positions import _spool


class TestEmpty:
    """empty() of a 0-d coordinate."""

    def test_scalar_coord_empties_to_a_blank(self):
        """A 0-d blank, where dascore keeps an uninitialized label."""
        coord = dasrust.core.get_coord(data=np.array(5.0))
        out = coord.empty()
        assert out._partial and out.shape == () and out.dtype == np.float64


class TestUnits:
    """Unit answers that dascore caches by what the session asked first.

    Off the releases the units core's table is of, dascore answers every
    unit string, and the answers are its own.
    """

    on = dasrust._engine.units_core("on")[1]

    @staticmethod
    def fresh():
        """Empty dascore's and pint's caches, as a session starts them."""
        units = dascore.units
        for found in vars(units.get_registry()._cache).values():
            found.clear()
        units.get_registry()._base_units_cache.clear()
        for name in dir(units):
            getattr(getattr(units, name), "cache_clear", lambda: None)()

    @pytest.mark.parametrize(
        ("before", "own", "to", "theirs", "fresh"),
        [
            (("mm*mile", "cm**2"), "mile*mm", "cm**2", 16093.439999999999, 16093.44),
            (("0.001 km", "ft"), "m", "ft", 3.280839895013124, 3.2808398950131235),
        ],
    )
    def test_conversion_factors_are_a_first_calls(self, before, own, to, theirs, fresh):
        """Quantities equal by value, in another order or of another
        magnitude and unit, reuse an earlier conversion's factors.
        """

        def converted(dc):
            self.fresh()
            dascore.units.conversion_factors(*before)
            coord = dc.get_coord(data=np.array([1.0]), units=own)
            return coord.convert_units(to).values[0]

        assert converted(dascore) == theirs
        assert converted(dasrust) == (fresh if self.on else theirs)
        self.fresh()
        assert dascore.units.conversion_factors(own, to)[0] == fresh

    @pytest.mark.parametrize(
        ("before", "own", "to", "cached"),
        [
            (
                ("m", "12 inch"),
                "m",
                "ft",
                (39.37007874015748, 0.0, 0.08333333333333333),
            ),
            (("1.0 min", "s"), "min", "s", (60.0, 0.0, 1.0)),
        ],
    )
    def test_cached_factors_are_an_earlier_calls(self, before, own, to, cached):
        """After a conversion equal by value, dascore's factors are that
        one's, of their types; the core's are a first call's.
        """
        self.fresh()
        dascore.units.conversion_factors(*before)
        theirs = dascore.units.conversion_factors(own, to)
        self.fresh()
        first = dascore.units.conversion_factors(own, to)
        assert repr(theirs) == repr(cached) != repr(first)
        if self.on:
            assert repr(dasrust._engine.units_core("factors", own, to)) == repr(
                (True, first)
            )

    @pytest.mark.parametrize(
        ("before", "spells"),
        [
            (
                lambda units: units.get_quantity_str(units.get_quantity("s**(1/3)*m")),
                False,
            ),
            (
                lambda units: (
                    units.get_factor_and_unit("s**(1/3)*m", simplify=True),
                    units._unit_to_str.cache_clear(),
                ),
                True,
            ),
        ],
        ids=["spelling", "base units"],
    )
    def test_rounded_exponents_keep_their_order(self, before, spells):
        """A rounded exponent is spelled in the first order dascore met,
        whether it spelled the units or found their base units first.
        dasrust spells a coordinate's units as it makes it, where dascore
        waits for `unit_str`, so with dascore answering, that spelling
        comes first where `spells`.
        """

        def spelled(dc):
            self.fresh()
            before(dascore.units)
            coord = dc.get_coord(data=np.array([1.0]), units="m*s**(1/3)")
            # simplified first, as reading the units' own spelling would
            # cache it for the simplified units too
            simplest = coord.simplify_units().unit_str
            return simplest, coord.unit_str

        first = "s ** 0.3333333333333333 * m ** 1"
        own = "m ** 1 * s ** 0.3333333333333333"
        self.fresh()
        fresh = dascore.get_coord(data=np.array([1.0]), units="m*s**(1/3)")
        assert (fresh.simplify_units().unit_str, fresh.unit_str) == (own, own)
        assert spelled(dascore) == (first, first)
        assert spelled(dasrust) == ((own, own) if self.on or spells else (first, first))

    LATER = """
import warnings; warnings.simplefilter("ignore")
import pint; pint.__version__ = {pint!r}
import numpy as np
import dascore.units as du
import dasrust
import {lib} as dc
ureg = du.get_registry()
dasrust.get_coord(data=np.array([1.0]), units="km/s").convert_units("m/s")
before = dc.get_coord(data=np.array([1.0]), units={units!r})
{change}
def tried(f):
    try:
        return f()
    except Exception as error:
        return type(error).__name__, [e["msg"] for e in error.errors()]
print(repr((tried(lambda: {kept}), tried(lambda: {after}))))
"""

    def later(self, units, change, kept, after) -> list[str]:
        """What dasrust and dascore give, each in a process of its own under
        this pint's version, of a coordinate made while the core answers
        and then `change` made, and of one made after.
        """
        out = []
        for lib in ("dasrust", "dascore"):
            script = self.LATER.format(
                lib=lib,
                pint=pint.__version__,
                units=units,
                change=change,
                kept=kept,
                after=after,
            )
            done = subprocess.run(
                [sys.executable, "-c", script],
                capture_output=True,
                text=True,
                check=True,
            )
            out.append(done.stdout.strip())
        return out

    def test_units_keep_the_tables_reading_of_a_made_prefix(self):
        """A prefixed unit pint makes on first use, its prefix redefined:
        dascore's coordinate holds the unit pint made then, dasrust's the
        name, which pint makes again under the new prefix. One made after
        reads as pint does in both.
        """
        ours, theirs = self.later(
            "qm",
            'ureg.define("quecto- = 1e-27 = q-")',
            "before.convert_units('m').values.tolist()",
            "dc.get_coord(data=np.array([1.0]), units='qs')"
            ".convert_units('s').values.tolist()",
        )
        assert theirs == repr(([1e-30], [1e-27]))
        assert ours == (repr(([1e-27], [1e-27])) if self.on else theirs)

    def test_units_keep_the_tables_reading_of_a_magnitude(self):
        """A magnitude setting changed: dascore's coordinate holds the float
        it made, dasrust's quantity is made again under the setting. Units
        given after are refused in both, as their quantity has no hash.
        """
        ours, theirs = self.later(
            "m/m",
            "ureg.force_ndarray = True",
            "type(before.units.magnitude).__name__",
            "dc.get_coord(data=np.array([1.0]), units='mm/s')",
        )
        refused = (
            "ValidationError",
            ["Value error, Units must name a single unit, got 'mm/s'."],
        )
        assert theirs == repr(("float", refused))
        assert ours == (repr(("ndarray", refused)) if self.on else theirs)


class TestManager:
    """Coordinate managers."""

    def test_blank_keeps_its_fraction_step(self):
        """Where dascore's step reads back as text, dasrust's stays a Fraction."""

        def step(dc):
            blank = dc.core.get_coord(step=Fraction(1, 1024), shape=(101,))
            return dc.get_coord_manager({"time": blank}, dims=("time",))["time"].step

        assert step(dascore) == "1/1024"
        assert step(dasrust) == Fraction(1, 1024)

    @pytest.mark.parametrize(
        ("step", "quotient"),
        [
            ((Fraction(1, 2), Fraction(1, 4)), Fraction(2)),
            ((2**128, 2**128), Fraction(1)),
        ],
        ids=["fractions", "wide"],
    )
    def test_blank_holds_a_pair_step_as_its_quotient(self, step, quotient):
        """Where dascore's blank keeps the pair, with no id, dasrust's holds
        their quotient, with the id of a blank of that step.
        """
        theirs = dascore.get_coord(step=step, shape=(3,))
        assert theirs.step == step
        with pytest.raises(dascore.exceptions.ParameterError, match="object arrays"):
            theirs.data_id
        ours = dasrust.get_coord(step=step, shape=(3,))
        assert type(ours.step) is Fraction and ours.step == quotient
        assert ours.data_id == dascore.get_coord(step=quotient, shape=(3,)).data_id

    @pytest.mark.parametrize("step", [Fraction(1, 100), Fraction(1, 1024)])
    def test_an_empty_time_keeps_a_fraction_step_with_an_id(self, step):
        """One dascore has none for, though its spool lists the patch."""

        def held(dc, step):
            start = np.datetime64("2024-01-01", "ns")
            time = dc.get_coord(start=start, step=step, shape=0)
            patch = dc.Patch(np.zeros((1, 0)), {"time": time}, ("channel", "time"))
            return time, dc.spool([patch])

        theirs, spool = held(dascore, step)
        with pytest.raises(dascore.exceptions.ParameterError, match="object arrays"):
            theirs.data_id
        assert len(spool.get_contents()) == len(spool.select(time=(None, None))) == 1
        ours, spool = held(dasrust, step)
        assert ours.step == step
        assert len(spool.get_contents()) == len(spool.select(time=(None, None))) == 1
        assert ours.data_id != held(dasrust, step / 2)[0].data_id
        # one of whole nanoseconds is the step a duration states
        if step == Fraction(1, 100):
            same, _ = held(dasrust, np.timedelta64(10, "ms"))
            assert ours.data_id == same.data_id == held(dascore, same.step)[0].data_id

    def test_unknown_private_says_so(self):
        """A private name the manager lacks is named a dascore private."""
        cm = dasrust.get_coord_manager({"x": np.arange(3)}, dims=("x",))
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
        """Where dascore raises numpy's TypeError subclass, dasrust raises TypeError."""
        with pytest.raises(TypeError) as info:
            _snap_by_time(dasrust)
        assert type(info.value) is TypeError
        both(_snap_by_time)

    def test_no_numpy_warnings_or_validator_input(self):
        """Where dascore warns of overflow and shows its input, dasrust does neither."""
        before = dasrust.set_integer_wrapping(True)
        try:
            made = run(_int8_overflow, dasrust)
        finally:
            dasrust.set_integer_wrapping(before)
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
    for dc in (dascore, dasrust):
        made = run(lambda d: len(d.spool(path).update(on_error=on_error)), dc)
        said = tuple(w for w in made.warnings if w[0] is not ResourceWarning)
        error = made.error and (type(made.error), str(made.error))
        out[dc.__name__] = SimpleNamespace(error=error, value=made.value, warnings=said)
        (path / f".{dc.__name__}_index.sqlite3").unlink()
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
        assert out["dasrust"].value == 1
        assert out["dasrust"].warnings[0][1].startswith("Symlink loop; skipping ")

    def test_link_to_itself(self, walked):
        """A link resolving to itself is reported too, or raised on asking."""
        (walked / "sub" / "me").symlink_to(walked / "sub" / "me")
        out = _report(walked, on_error="raise")
        assert out["dasrust"].error[0] is dascore.exceptions.ScanError
        assert "Symlink loop" in out["dasrust"].error[1]

    def test_name_not_utf8(self, walked):
        """A name an index cannot store is reported, not written and failed."""
        name = os.fsencode(walked / "sub") + b"/bad\xff.h5"
        try:
            with open(name, "wb") as file:
                file.write(b"x")
        except (OSError, UnicodeDecodeError):
            pytest.skip("the filesystem takes no such name")
        out = _report(walked)
        assert out["dascore"].error[0] is UnicodeEncodeError
        assert out["dasrust"].value == 1
        assert (
            out["dasrust"]
            .warnings[0][1]
            .startswith("Name is not valid UTF-8; skipping ")
        )

    @pytest.mark.skipif(sys.platform == "win32", reason="chmod locks no folder")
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
        assert out["dasrust"].value == 1
        assert out["dasrust"].warnings[0][1].startswith("Permission denied; skipping ")

    def test_link_through_a_file(self, walked):
        """A link through a file is a dangling link; the folder's files stay."""
        (walked / "sub" / "through.h5").symlink_to(walked / "sub" / "a.h5" / "x")
        out = _report(walked)
        assert out["dasrust"].value == 1 and not out["dasrust"].warnings
        assert out["dascore"].value <= 1


def _caught(call):
    """The messages of the warnings a call issues."""
    with warnings.catch_warnings(record=True) as got:
        warnings.simplefilter("always")
        call()
    return [str(w.message) for w in got]


class TestUpdateWarnings:
    """An update's native warnings come at the next engine call."""

    def test_index_runs_warning(self, tmp_path):
        """A file of more segments than max_index_runs warns after its update."""
        patch = dascore.get_example_patch()
        gaps = [0, 1, 10, 11, 20, 21, *range(30, 30 + patch.shape[0] - 6)]
        path = tmp_path / "s.h5"
        segmented = patch.update_coords(distance=np.array(gaps, float))
        dascore.write(segmented, path, "DASDAE")
        with h5py.File(path, "a") as h5:
            for name in h5["waveforms"]:
                h5[f"waveforms/{name}/_coord_distance"].attrs["step"] = 1.0
        with dascore.config_context(max_index_runs=2):
            theirs = _caught(lambda: dascore.spool(tmp_path).update())
            assert any("4 segments" in w for w in theirs)
            (tmp_path / ".dascore_index.sqlite3").unlink(missing_ok=True)
            ours = _caught(lambda: dasrust.spool(tmp_path).update())
            assert not any("4 segments" in w for w in ours)
            later = _caught(lambda: dasrust.get_coord(data=np.arange(3.0)))
        assert any("4 segments" in w for w in later)


def _count(index):
    """The sources an index file holds."""
    with closing(sqlite3.connect(index)) as con:
        return con.execute("SELECT count(*) FROM sources").fetchone()[0]


class TestMissingDependencyCounts:
    """An update counts the files a reader's missing dependency skipped a
    batch of 500 at a time, and warns of them as it scans each.
    """

    def test_counted_per_batch(self, tmp_path, monkeypatch):
        """600 files needing it: dascore's error counts 600, dasrust's the
        500 of its first batch.
        """

        def unavailable(self, *args, **kwargs):
            raise dascore.exceptions.MissingOptionalDependencyError(
                "fixture", name="hf1_missing"
            )

        monkeypatch.setattr(PickleIO, "scan", unavailable)
        source = tmp_path / "source"
        source.mkdir()
        dascore.get_example_patch().io.write(source / "000.pkl", "PICKLE")
        for k in range(1, 600):
            shutil.copy(source / "000.pkl", source / f"{k:03}.pkl")
        for dc, count in ((dascore, 600), (dasrust, 500)):
            work = Path(shutil.copytree(source, tmp_path / dc.__name__))
            with dascore.config_context(allow_pickle_format=True):
                made = run(lambda: dc.spool(work).update(progress=None))
            assert isinstance(
                made.error, dascore.exceptions.MissingOptionalDependencyError
            )
            assert f"hf1_missing ({count} files)" in str(made.error), dc.__name__

    def test_warned_per_batch(self, tmp_path, monkeypatch):
        """600 files needing it beside a patch: dascore warns once, counting
        600, dasrust once for each of its two batches.
        """

        def unavailable(self, *args, **kwargs):
            raise dascore.exceptions.MissingOptionalDependencyError(
                "fixture", name="hf1_missing"
            )

        monkeypatch.setattr(PickleIO, "scan", unavailable)
        source = tmp_path / "source"
        source.mkdir()
        small = dascore.get_example_patch().select(
            time=(None, 3), distance=(None, 2), samples=True
        )
        small.io.write(source / "000.pkl", "PICKLE")
        for k in range(1, 600):
            shutil.copy(source / "000.pkl", source / f"{k:03}.pkl")
        small.io.write(source / "patch.h5", "DASDAE")
        counted = {}
        for dc in (dascore, dasrust):
            work = Path(shutil.copytree(source, tmp_path / dc.__name__))
            with dascore.config_context(allow_pickle_format=True):
                made = run(lambda: dc.spool(work).update(progress=None))
            assert made.error is None and len(made.value) == 1
            found = [
                re.search(r"hf1_missing \((\d+) files\)", w) for _, w in made.warnings
            ]
            counted[dc] = [int(x[1]) for x in found if x]
        assert counted[dascore] == [600]
        # as the walk orders the patch's file among the pickles
        assert sorted(counted[dasrust]) in ([100, 500], [101, 499])

    def test_raised_as_an_error(self, tmp_path, monkeypatch):
        """A patch, then 600 files needing it, read through dascore with its
        warning raised as an error: dascore raises at the update's end,
        keeping the 500 of the batch before the last, dasrust at the first
        batch, keeping none; the next update, of the patch's folder, walks
        the whole directory in dascore's alone.
        """

        def unavailable(self, *args, **kwargs):
            raise dascore.exceptions.MissingOptionalDependencyError(
                "fixture", name="hf1_missing"
            )

        monkeypatch.setattr(PickleIO, "scan", unavailable)
        source = tmp_path / "source"
        (source / "a").mkdir(parents=True)
        (source / "b").mkdir()
        small = dascore.get_example_patch().select(
            time=(None, 3), distance=(None, 2), samples=True
        )
        small.io.write(source / "a" / "patch.h5", "DASDAE")
        small.io.write(source / "b" / "000.pkl", "PICKLE")
        for k in range(1, 600):
            shutil.copy(source / "b" / "000.pkl", source / "b" / f"{k:03}.pkl")
        kept = {}
        for dc in (dascore, dasrust):
            work = Path(shutil.copytree(source, tmp_path / dc.__name__))
            config = dascore.config_context(allow_pickle_format=True)
            with dasrust.native_readers(False), config:
                with warnings.catch_warnings(), pytest.raises(UserWarning):
                    warnings.simplefilter("error", UserWarning)
                    dc.spool(work).update(paths=["a", "b"], progress=None)
                index = work / f".{dc.__name__}_index.sqlite3"
                rows = [_count(index)]
                spool = run(lambda: dc.spool(work).update(paths=["a"], progress=None))
                said = [w for _, w in spool.warnings if "ignoring paths" in w]
                kept[dc] = (*rows, len(spool.value), _count(index), len(said))
        assert kept == {dascore: (500, 1, 601, 1), dasrust: (0, 1, 1, 0)}


class TestSpoolSelection:
    """Selections replayed onto a spool's rows where dasrust differs."""

    def test_float32_envelopes_present_as_float64(self):
        """After a relative selection, float32 envelopes present as float64."""

        def contents(dc):
            x = np.arange(5, dtype=np.float32) * np.float32(0.1)
            patch = dc.Patch(data=np.zeros(5), coords={"x": x}, dims=("x",))
            return dc.spool([patch]).select(x=(0.1, None), relative=True).get_contents()

        expected, out = contents(dascore), contents(dasrust)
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
        out = spool(dasrust)
        assert len(out) == 1
        with pytest.raises(dascore.exceptions.ParameterError, match="integers"):
            list(out)

    @pytest.mark.parametrize("kind", ["numbers", "durations"])
    @pytest.mark.parametrize("route", ["after samples", "in a hole"])
    def test_positions_follow_the_selection(self, route, kind):
        """
        Positions are of the patches a range keeps, A and C, after a sample
        range or in a hole between runs, where dascore's count the B it
        dropped (DASDAE/dascore#1832).
        """

        def positions(dc):
            stations = lambda s: [p.attrs.station for p in s]  # noqa: E731
            fresh = lambda: _spool(dc, route, kind)  # noqa: E731
            mask = run(lambda: stations(fresh()[np.array([True, True])]))
            return (
                len(fresh()),
                stations(fresh()[1:2]),
                stations(fresh()[[1]]),
                [stations(w) for w in fresh().split(size=1)],
                mask.value if mask.error is None else type(mask.error),
            )

        assert positions(dascore) == (2, [], [], [["A"], [], ["C"]], IndexError)
        assert positions(dasrust) == (2, ["C"], ["C"], [["A"], ["C"]], ["A", "C"])

    @pytest.mark.parametrize("where", ["memory", "directory"])
    def test_a_range_in_units_drops_rows_without_units(self, where, tmp_path):
        """
        A range in units drops A, whose `x` has no units and whose numbers
        fall outside it, before the spool is read, where dascore counts it
        until then and positions follow that count: of A, B and C, dascore's
        `s[0:1]` holds none, `split(size=1)` an empty spool, and a mask of
        the two kept raises.
        """

        def fresh(dc):
            made = [
                dc.Patch(
                    data=np.zeros(10), coords={"x": np.arange(10.0) + k}, dims=("x",)
                ).update_attrs(station=station)
                for station, k in zip("ABC", (0, 20, 25), strict=True)
            ]
            spool = dc.spool(made)
            if where == "directory":
                path = Path(tempfile.mkdtemp(prefix=dc.__name__, dir=tmp_path))
                for patch in made:
                    patch.io.write(path / f"{patch.attrs.station}.h5", "DASDAE")
                spool = dc.spool(path).update(progress=None)
            m = dc.get_quantity("m")
            return spool.select(x=(20 * m, 29 * m))

        def positions(dc):
            stations = lambda s: [p.attrs.station for p in s]  # noqa: E731
            masks = [np.ones(n, dtype=bool) for n in (2, 3)]
            masked = [run(lambda m=m: stations(fresh(dc)[m])) for m in masks]
            spool = fresh(dc)
            return (
                len(spool),
                stations(fresh(dc)[0:1]),
                stations(fresh(dc)[[1]]),
                [stations(w) for w in fresh(dc).split(size=1)],
                [x.value if x.error is None else type(x.error) for x in masked],
                (len(list(spool)), len(spool)),
            )

        error = dascore.exceptions.ParameterError
        theirs = (3, [], ["B"], [[], ["B"], ["C"]], [error, ["B", "C"]], (2, 2))
        assert positions(dascore) == theirs
        ours = (2, ["B"], ["C"], [["B"], ["C"]], [["B", "C"], error], (2, 2))
        assert positions(dasrust) == ours


@pytest.fixture
def dasdae_file(tmp_path):
    """A DASDAE file."""
    path = tmp_path / "x.h5"
    dascore.write(dascore.get_example_patch(), path, "DASDAE")
    return path


class TestReaders:
    """A built-in reader is the engine's by its class and the pin."""

    def test_replaced_method_not_followed(self, dasdae_file, monkeypatch):
        """A method replaced on a built-in reader runs in dascore; dasrust reads
        natively, unless native readers are off.
        """
        io = dascore.io.core.FiberIO.manager.get_fiberio(format="DASDAE", version="2")

        def get_metadata(self, resource, snap=None, **kwargs):
            raise RuntimeError("replaced")

        monkeypatch.setattr(type(io), "get_metadata", get_metadata)
        with pytest.raises(RuntimeError, match="replaced"):
            dascore.read(dasdae_file)
        assert len(dasrust.read(dasdae_file)) == 1
        with dasrust.native_readers(False), pytest.raises(RuntimeError):
            dasrust.read(dasdae_file)

    def test_replaced_default_snap_followed(self, monkeypatch):
        """The snap a read takes by default is the one dascore finds on the
        metadata method the class holds, a replacement's too: dasrust reads
        under it natively, the replacement not run. A single-file spool's
        row dasrust reads takes the default in force at its read, where
        dascore's takes the one in force when the spool was made.
        """
        path = fetch("terra15_das_1_trimmed.hdf5")
        io = dascore.io.core.FiberIO.manager.get_fiberio(format="TERRA15", version="4")
        cls = type(io)
        original, ran = cls.get_metadata, []

        def get_metadata(self, resource, snap=False, **kwargs):
            ran.append(snap)
            return original(self, resource, snap=snap)

        with monkeypatch.context() as replaced:
            replaced.setattr(cls, "get_metadata", get_metadata)
            expected = run(lambda: list(dascore.read(path)))
            assert ran == [False]
            before = dasrust._engine.native_counts()[0]
            assert_same(expected, run(lambda: list(dasrust.read(path))))
            assert ran == [False]
            assert dasrust._engine.native_counts()[0] > before
            spools = [lib.spool(path) for lib in (dascore, dasrust)]
        theirs, ours = (x[0].get_coord("time") for x in spools)
        assert theirs == dascore.read(path, snap=False)[0].get_coord("time")
        assert ours == dascore.read(path)[0].get_coord("time")

    def test_dashdf5_dim_map_order(self):
        """A DASHDF5 manager's dim map iterates in its coordinates' order."""
        path = fetch("PoroTomo_iDAS_1.h5")
        expected, actual = (lib.read(path)[0].coords for lib in (dascore, dasrust))
        assert list(expected.dim_map) == ["time", "trace", "channel", "x", "y", "z"]
        assert list(actual.dim_map) == list(actual.coord_map)
        assert dict(expected.dim_map) == dict(actual.dim_map)

    def test_off_the_pin(self, dasdae_file):
        """With another dascore installed, dasrust warns at import and reads
        every format through dascore.
        """
        code = (
            "import warnings, dascore\n"
            "dascore.__version__ = '0.1.27'\n"
            "with warnings.catch_warnings(record=True) as caught:\n"
            "    warnings.simplefilter('always')\n"
            "    import dasrust\n"
            "assert any('not the release' in str(w.message) for w in caught)\n"
            f"dasrust.read({str(dasdae_file)!r})\n"
            "assert dasrust._engine.native_counts() == (0, 0)\n"
        )
        subprocess.run([sys.executable, "-c", code], check=True, timeout=120)

    @pytest.mark.parametrize(
        ("version", "pinned"),
        [
            ("1.0b1", True),
            ("1.0.0b1+local.1", True),
            ("1.0.0b1.post1", False),
            ("1.0.0b1.dev3+g1234567", False),
            ("1.0.0b2", False),
            ("not a version", False),
        ],
    )
    def test_versions_of_the_pin(self, version, pinned):
        """The installed dascore is the pin where its version equals the
        pinned release as PEP 440 compares them, a local part aside.
        """
        code = (
            "import warnings, dascore\n"
            f"dascore.__version__ = {version!r}\n"
            "with warnings.catch_warnings(record=True) as caught:\n"
            "    warnings.simplefilter('always')\n"
            "    import dasrust\n"
            "warned = any('not the release' in str(w.message) for w in caught)\n"
            f"assert warned is {not pinned}, warned\n"
        )
        subprocess.run([sys.executable, "-c", code], check=True, timeout=120)

    @pytest.mark.parametrize(
        ("package", "name", "patches"),
        [
            ("pymseed", "etna_9n_3chan_10s.mseed", 3),
            ("segyio", "small_channel_patch.sgy", 1),
        ],
    )
    def test_no_optional_package(self, tmp_path, package, name, patches):
        """Without the package dascore's reader needs, dascore's read, scan
        and update of the file raise MissingOptionalDependencyError, where
        dasrust reads it natively and its update indexes it.
        """
        path = fetch(name)
        code = (
            "import shutil, sys, warnings\n"
            f"sys.modules[{package!r}] = None\n"
            "import dascore, dasrust\n"
            "from dascore.exceptions import MissingOptionalDependencyError\n"
            "from pathlib import Path\n"
            f"path, work = {str(path)!r}, Path({str(tmp_path)!r})\n"
            "def raised(call):\n"
            "    try:\n"
            "        call()\n"
            "    except MissingOptionalDependencyError:\n"
            "        return True\n"
            "    return False\n"
            "for dc in (dascore, dasrust):\n"
            "    folder = work / dc.__name__\n"
            "    folder.mkdir()\n"
            "    shutil.copy(path, folder)\n"
            "    with warnings.catch_warnings():\n"
            "        warnings.simplefilter('error')\n"
            "        made = [\n"
            "            lambda: len(dc.read(path)),\n"
            "            lambda: len(dc.scan(path)),\n"
            "            lambda: len(dc.spool(folder).update()),\n"
            "        ]\n"
            "        found = [raised(m) or m() for m in made]\n"
            "    print(dc.__name__, found)\n"
            "    if dc is dascore:\n"
            "        assert found == [True] * 3, found\n"
            "    else:\n"
            f"        assert found == [{patches}] * 3, found\n"
            "        assert all(dasrust._engine.native_counts())\n"
        )
        subprocess.run([sys.executable, "-c", code], check=True, timeout=120)


class TestPlanAccidents:
    """Re-planned members load as the plain path loads them."""

    def test_duration_window_with_units(self):
        """A chunk of a concatenation along durations in seconds: the
        members' windows select as durations, so the outputs' data ids
        differ from dascore's, which select them as quantities; the
        contents and data agree.
        """

        def planned(dc):
            patches = [
                dc.Patch(
                    data=np.arange(6.0) + k,
                    coords={"time": (np.arange(6) + 6 * k) * np.timedelta64(1, "s")},
                    dims=("time",),
                ).set_units(time="s")
                for k in range(2)
            ]
            spool = dc.spool(patches).concatenate(time=None)
            return spool.chunk(time=np.timedelta64(4, "s"), keep_partial=True)

        theirs, mine = planned(dascore), planned(dasrust)
        ids = [[p.attrs.data_id for p in x] for x in (theirs, mine)]
        assert ids[0] != ids[1]
        both(lambda dc: [p.data for p in planned(dc)])
        both(lambda dc: planned(dc).get_contents())

    def test_fill_of_a_fill(self):
        """A fill of a fill loads in dasrust; dascore's raises."""
        filled = lambda dc: (  # noqa
            dc.get_example_spool("random_das", time_gap=1, length=4)
            .fill_gaps(time=0.5)
            .fill_gaps("time")
        )
        with pytest.raises(ValueError, match="Unsupported filesystem"):
            list(filled(dascore))
        (patch,) = filled(dasrust)
        (want,) = dascore.get_example_spool(
            "random_das", time_gap=1, length=4
        ).fill_gaps("time")
        assert patch.get_coord("time") == want.get_coord("time")
        np.testing.assert_array_equal(patch.data, want.data)

    def test_fill_over_kinds(self):
        """A view of a fill over numbers and durations (spool chain 856):
        dascore's raises as it loads, dasrust's loads.
        """
        case, steps = spool_chain(856)

        def viewed(dc):
            spool = build_spool(dc, case, None)
            rng = np.random.default_rng(3)
            for step in steps[:4]:
                spool, _ = _step(dc, spool, step, rng, None)
            return [p.shape for p in spool]

        with pytest.raises(TypeError, match="NaTType"):
            viewed(dascore)
        assert viewed(dasrust)

    def test_pieces_planned_once(self, tmp_path):
        """Explicit windows' pieces: dascore's follow an update of their
        source and plan each view anew; dasrust's are planned once.
        """
        spool = dascore.get_example_spool("random_das", time_gap=1, length=3)
        windows = np.array([[10, 20]])

        def pieces(dc):
            root = tmp_path / dc.__name__
            dascore.examples.spool_to_directory(dascore.spool(list(spool)[:2]), root)
            (root / ".dascore_index.sqlite3").unlink(missing_ok=True)
            source = dc.spool(root).update(progress=None)
            out = source.select(distance=windows)
            spool[2].io.write(root / "late.h5", "DASDAE")
            source.update(progress=None)
            paths = (
                out.get_contents()["source_path"],
                out[:1].get_contents()["source_path"],
            )
            return len(out), paths[0][0].rsplit("/", 1)[0] == paths[1][0].rsplit(
                "/", 1
            )[0]

        assert pieces(dascore) == (3, False)
        assert pieces(dasrust) == (2, True)

    def test_size_chunk_of_pieces(self):
        """A chunk by data size over pieces of patches stating no time
        step (spool chain 756): dascore's raises, dasrust's plans.
        """
        case, steps = spool_chain(756)

        def chunked(dc):
            rng = np.random.default_rng(0)
            pieces, _ = _step(dc, build_spool(dc, case, None), steps[0], rng, None)
            return len(pieces.chunk(time=steps[2][1]["time"], keep_partial=True))

        with pytest.raises(dascore.exceptions.ChunkError, match="sampling interval"):
            chunked(dascore)
        assert chunked(dasrust) == 13

    def test_windows_on_a_rider(self):
        """Pieces of windows on a rider: dascore's contents leave out its
        units and step; the rest agrees.
        """

        def pieces(dc):
            patch = dc.get_example_patch()
            lat = np.cumsum(np.linspace(1, 2, patch.shape[0]))
            spool = dc.spool([patch.update_coords(lat=("distance", lat))])
            return spool.select(lat=[[3, 9]])

        assert {"lat_units", "lat_step"} - set(pieces(dascore).get_contents())
        assert {"lat_units", "lat_step"} <= set(pieces(dasrust).get_contents())
        cut = lambda dc: pieces(dc).select(distance=(None, 2)).get_contents()  # noqa
        assert cut(dascore)["lat_max"].notna().all()
        assert cut(dasrust)["lat_max"].isna().all()
        both(
            lambda dc: (
                pieces(dc)
                .get_contents()
                .drop(columns=["lat_units", "lat_step"], errors="ignore")
                .sort_index(axis=1),
                list(pieces(dc)),
            )
        )


class TestPlanSamples:
    """A plan row's sample range restated on its untrimmed coordinate."""

    def test_at_the_dtype_edge(self):
        """An int8 coordinate ending at 127: dascore's rebuild wraps and
        refuses; dasrust's selects.
        """

        def selected(dc):
            x = np.array([125, 126, 127], dtype="int8")
            p = dc.Patch(data=np.zeros(3), coords={"x": x}, dims=("x",))
            return dc.spool([p]).chunk(x=None).select(x=(0, 2), samples=True)[0]

        with pytest.raises(dascore.exceptions.CoordError):
            selected(dascore)
        assert selected(dasrust).get_array("x").tolist() == [125, 126]


def _cells(channels, start=0.0):
    """Ten seconds of these channels at 10 Hz, every sample telling its place."""
    channels, ticks = np.asarray(channels), np.arange(100) + round(start * 10)
    return dascore.Patch(
        data=channels[:, None] * 1000.0 + ticks,
        coords={"channel": channels, "time": ticks / 10},
        dims=("channel", "time"),
    )


def _spans(patches):
    """Each patch's first and last time, its samples checked to be its own."""
    out = []
    for patch in patches:
        channel, time = patch.get_array("channel"), patch.get_array("time")
        assert np.allclose(patch.data, channel[:, None] * 1000 + time * 10)
        out.append((round(float(time[0]), 6), round(float(time[-1]), 6)))
    return out


class TestPlansOfACut:
    """Plans over patches a selection cut, by the coordinates they were cut
    from (#107).
    """

    @staticmethod
    def spools(tmp_path, patches):
        """A directory of these patches as dascore's spool and as dasrust's."""
        for number, patch in enumerate(patches):
            dascore.write(patch, tmp_path / f"{number}.h5", "DASDAE")
        return [lib.spool(tmp_path).update(progress=None) for lib in (dascore, dasrust)]

    def test_made_alike(self, tmp_path):
        """Patches of 10 and of 13 channels cut to the same five: dascore
        joins them, dasrust does not, and drops each one's incomplete window.
        """
        patches = [_cells(range(10)), _cells(range(13), start=10)]
        theirs, ours = (
            x.select(channel=(4, 8)) for x in self.spools(tmp_path, patches)
        )
        assert _spans(theirs.chunk(time=None)) == [(0, 19.9)]
        assert _spans(ours.chunk(time=None)) == [(0, 9.9), (10, 19.9)]
        windows = [(0, 3.9), (4, 7.9), (8, 11.9), (12, 15.9), (16, 19.9)]
        assert _spans(theirs.chunk(time=4)) == windows
        kept = [(0, 3.9), (4, 7.9), (10, 13.9), (14, 17.9)]
        assert _spans(ours.chunk(time=4)) == kept
        every = _spans(ours.chunk(time=4, keep_partial=True))
        assert every == sorted([*kept, (8, 9.9), (18, 19.9)])

    def test_overlap_held_twice(self, tmp_path):
        """Where such patches overlap in time, each keeps the overlap."""
        patches = [_cells(range(10)), _cells(range(13), start=5)]
        theirs, ours = (
            x.select(channel=(4, 8)).chunk(time=None)
            for x in self.spools(tmp_path, patches)
        )
        assert _spans(theirs) == [(0, 14.9)]
        assert _spans(ours) == [(0, 9.9), (5, 14.9)]

    def test_refused_when_merged_again(self, tmp_path):
        """Labels that differ between equal ends: dascore keeps the patches
        apart, dasrust refuses to join them.
        """
        patches = [_cells([0, 2, 4, 9]), _cells([0, 3, 5, 9], start=10)]
        theirs, ours = (
            x.select(channel=(1, -1), relative=True).chunk(time=None).chunk(time=None)
            for x in self.spools(tmp_path, patches)
        )
        assert _spans(theirs) == [(0, 9.9), (10, 19.9)]
        with pytest.raises(dascore.exceptions.CoordMergeError):
            list(ours)

    def test_contents(self):
        """The contents of a plan state the labels there were before the cut,
        of text and of times with no step; the patches are dascore's.
        """
        times = np.array([0.4, 1.1, 1.5])
        patch = dascore.Patch(
            data=np.ones((3, 3)),
            coords={"time": times, "station": ["A", "B", "C"], "x": ("time", times)},
            dims=("station", "time"),
        )
        plans = [
            lib.spool([patch])
            .select(x=(1, 1.2))
            .select(station=(1, None), samples=True)
            .concatenate(shot=None)
            for lib in (dascore, dasrust)
        ]
        names = ["time_min", "time_max", "station_min"]
        stated = [list(x.get_contents()[names].iloc[0]) for x in plans]
        assert stated == [[1.1, 1.1, "B"], [0.4, 1.5, "A"]]
        theirs, ours = (x[0] for x in plans)
        for name in ("time", "station"):
            assert list(ours.get_array(name)) == list(theirs.get_array(name))

    def test_contents_of_a_range(self):
        """Times with no step that a range cuts: the contents of a plan along
        another dimension state the range's end and no step, where dascore's
        state the last label in it and the step of the two left; the patches
        are dascore's.
        """
        patch = dascore.Patch(
            data=np.ones((3, 1)),
            coords={"time": np.array([0.4, 1.1, 1.5]), "distance": [0]},
            dims=("time", "distance"),
        )
        for plan in ({"shot": None}, {"distance": None}):
            plans = [
                lib.spool([patch]).select(time=(None, 1.3)).concatenate(**plan)
                for lib in (dascore, dasrust)
            ]
            theirs, ours = (x.get_contents().iloc[0] for x in plans)
            assert (theirs["time_max"], ours["time_max"]) == (1.1, 1.3)
            assert theirs["time_step"] == pytest.approx(0.7)
            assert np.isnan(ours["time_step"])
            assert [list(x[0].get_array("time")) for x in plans] == [[0.4, 1.1]] * 2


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
        for dc, want in ((dasrust, matched), (dascore, not matched)):
            _, indexer = dc.get_coord(data=data).select(pattern)
            assert bool(np.asarray(indexer)[0]) is want, dc.__name__


class TestSingleSamplesDown:
    """Windows of single samples cut from a descending dimension."""

    @staticmethod
    def spool(dc, source, path, rider=True, depth=False, tops=(4.0, 2.0, 1.0)):
        """Patches of two samples, one and one, each sample its own label."""
        patches = []
        for labels in ([tops[0], tops[0] - 1], [tops[1]], [tops[2]]):
            coords = {"distance": np.array(labels)}
            if rider:
                marks = np.array([f"m{x:g}" for x in labels])
                coords["mark"] = ("distance", marks)
            if depth:
                coords["depth"] = ("distance", np.array(labels))
            patches.append(dc.Patch(np.array(labels), coords, ("distance",)))
        if source == "memory":
            return dc.spool(patches)
        for number, patch in enumerate(patches):
            patch.io.write(path / f"{number}.h5", "DASDAE")
        return dc.spool(path).update()

    @pytest.mark.parametrize("rider", [True, False])
    @pytest.mark.parametrize("source", ["memory", "directory"])
    @pytest.mark.parametrize(
        ("kwargs", "labels"),
        [
            ({"distance": 2.0}, [[4, 3], [2, 1]]),
            ({"distance": 2.0, "overlap": 1.0}, [[4, 3], [3, 2], [2, 1]]),
            ({"distance": None}, [[4, 3, 2, 1]]),
        ],
        ids=["windows", "overlapping", "whole"],
    )
    def test_samples_stay_with_their_labels(
        self, tmp_path, source, rider, kwargs, labels
    ):
        """Data and riders run down with the labels."""
        spool = self.spool(dasrust, source, tmp_path, rider).chunk(**kwargs)
        found = [patch.get_array("distance").tolist() for patch in spool]
        assert found == labels
        for patch, held in zip(spool, labels, strict=True):
            assert patch.data.tolist() == held
            if rider:
                assert patch.get_array("mark").tolist() == [f"m{x}" for x in held]

    @pytest.mark.parametrize("source", ["memory", "directory"])
    @pytest.mark.parametrize("name", ["distance", "depth"])
    def test_selected(self, tmp_path, source, name):
        """A selection of the windows, by their labels or by a rider's."""
        spool = self.spool(dasrust, source, tmp_path, depth=True)
        windows = spool.chunk(distance=2.0, conflict="drop")
        (patch,) = windows.select(**{name: (1.5, 2.5)})
        assert patch.data.tolist() == patch.get_array("distance").tolist() == [2]

    @pytest.mark.parametrize("source", ["memory", "directory"])
    def test_filled(self, tmp_path, source):
        """Windows of a stretch whose gap was filled."""
        spool = self.spool(dasrust, source, tmp_path, tops=(7.0, 3.0, 2.0))
        windows = spool.fill_gaps(distance=5, fill_value=0.0).chunk(distance=2.0)
        found = [(p.get_array("distance").tolist(), p.data.tolist()) for p in windows]
        assert found == [([7, 6], [7, 6]), ([5, 4], [0, 0]), ([3, 2], [3, 2])]

    def test_dascore_joins_them_upwards(self, tmp_path):
        """Ascending samples under the descending labels."""
        window = self.spool(dascore, "memory", tmp_path).chunk(distance=2.0)[1]
        assert window.get_array("distance").tolist() == [2, 1]
        assert window.data.tolist() == [1, 2]


class TestStepPastU64:
    """A grid's Python-int step past u64."""

    @pytest.mark.parametrize("step", [1 << 64, 1 << 70])
    def test_refused_naming_int64(self, step):
        """Both refuse a grid of two samples; dascore's text names object."""
        for dc, kind in ((dascore, "object"), (dasrust, "int64")):
            with pytest.raises(ValidationError, match=f"exceeds the {kind} range"):
                dc.get_coord(start=0, step=step, shape=(2,))

    @pytest.mark.parametrize("read", ["values", "min", "max"])
    @pytest.mark.parametrize("step", [1 << 64, 1 << 70])
    def test_one_sample_read(self, step, read):
        """A grid of one sample reads its label, where dascore's raises."""

        def got(dc):
            out = getattr(dc.get_coord(start=0, step=step, shape=(1,)), read)
            return np.asarray(out() if callable(out) else out).tolist()

        with pytest.raises(OverflowError, match=r"too (large|big) to convert"):
            got(dascore)
        assert got(dasrust) in ([0], 0)


class TestUnsignedPastInt64:
    """uint64 labels past an int64."""

    def test_held_as_a_grid(self):
        """DASRust's grid has a step and the grid's id; dascore's labels neither."""
        labels = np.array([2**63 + 2, 2**63 + 4, 2**63 + 6], dtype="uint64")
        theirs, ours = dascore.get_coord(data=labels), dasrust.get_coord(data=labels)
        assert theirs.step is None and not theirs.evenly_sampled
        assert ours.step == 2 and ours.evenly_sampled
        grid = dascore.get_coord(start=labels[0], step=np.uint64(2), shape=(3,))
        assert ours.data_id == grid.data_id != theirs.data_id

    def test_descending_top_from_past_the_range(self):
        """From 2**64, dasrust's grid gives none; dascore's labels all of themselves."""
        labels = np.array([2**64 - 1, 2**64 - 2, 2**64 - 3], dtype="uint64")

        def selected(dc):
            return dc.get_coord(data=labels).select((2**64, None))[0].values.tolist()

        assert selected(dascore) == labels.tolist() and selected(dasrust) == []


class TestRecordLabels:
    """Labels of a structured dtype."""

    def test_refused_where_dascore_holds_them(self):
        """Refused wherever given, where dascore holds and sorts the records
        and fails reading their extremes.
        """
        records = np.array([(3, 4.0), (1, 2.0)], dtype=[("a", "i4"), ("b", "f8")])
        theirs = dascore.get_coord(data=records)
        assert len(theirs[1:].data_id) == 32
        assert theirs.sort()[0].values.tolist() == [(1, 2.0), (3, 4.0)]
        with pytest.raises(TypeError, match="did not contain a loop"):
            theirs.min()
        coords = {"x": np.arange(2), "r": ("x", records)}
        patch = dascore.Patch(data=np.ones(2), coords=coords, dims=("x",))
        assert patch.select(x=(1, 1)).coords.get_array("r").tolist() == [(1, 2.0)]
        with pytest.raises(TypeError, match="not understood"):
            dascore.spool([patch]).get_contents()
        for build in (
            lambda: dasrust.get_coord(data=records),
            lambda: dasrust.Patch(data=np.ones(2), coords=coords, dims=("x",)),
        ):
            with pytest.raises(TypeError, match="do not hold record arrays"):
                build()


def _shifted_past_int8(dc):
    """int8 labels moved past int8 by `update(min=...)`."""
    coord = dc.core.get_coord(data=np.array([1, 5, 120], np.int8))
    return coord.update(min=np.int8(100)).values


class TestIntegerOverflow:
    """Integer overflow raises where numpy wraps."""

    def test_refused_where_numpy_wraps(self):
        """The labels wrap in dascore; dasrust refuses, naming the opt-out, and
        wraps alike inside it.
        """
        with pytest.raises(OverflowError, match=r"dasrust.integer_wrapping\(\)"):
            _shifted_past_int8(dasrust)
        assert _shifted_past_int8(dascore)[-1] < 0
        with dasrust.integer_wrapping():
            wrapped = _shifted_past_int8(dasrust)
        np.testing.assert_array_equal(wrapped, _shifted_past_int8(dascore))
        with pytest.raises(OverflowError):
            _shifted_past_int8(dasrust)

    def test_setting_for_the_process(self):
        """`set_integer_wrapping` sets it until set back, giving the setting
        before; the context manager restores whatever was set.
        """
        before = dasrust.set_integer_wrapping(True)
        try:
            assert not before
            with dasrust.integer_wrapping(False), pytest.raises(OverflowError):
                _shifted_past_int8(dasrust)
            np.testing.assert_array_equal(
                _shifted_past_int8(dasrust), _shifted_past_int8(dascore)
            )
        finally:
            dasrust.set_integer_wrapping(before)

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
            dasrust.get_coord(data=labels)
        both(lambda dc: dc.get_coord(data=labels))

    def test_compared_wrapping(self):
        """The comparator compares a refusal with dascore's wrap, counted."""
        take_ledger()
        both(_shifted_past_int8)
        assert take_ledger()["integer overflow"] == 1


def _expanded_by_window(dc, value):
    """The example spool expanded by a label group named `window`."""
    from dascore.core.inventory import OpticalPathLabel  # noqa: PLC0415

    patch, out = dc.examples.inventory_patch_pair()
    path = out.networks[0].fiber_arrays[0].optical_paths[0]
    label = OpticalPathLabel(
        distance_min=100.0, distance_max=200.0, group="window", value=value
    )
    out = out.replace(path, path.new(labels=(*path.labels, label)))
    return dc.spool(patch).attach_inventory(out).expand_by("window")


class TestCutLabelNames:
    """A split by a group named as cut's labels types it as cut does."""

    @pytest.mark.parametrize(
        ("value", "loaded", "refused"),
        [(1.5, 1, TypeError), ("north", "north", ValueError)],
    )
    def test_window_group(self, value, loaded, refused):
        """A fraction loads whole, and text or a fraction fails the contents."""
        theirs = _expanded_by_window(dascore, value)
        assert theirs.get_contents()["window"].tolist() == [value]
        assert [p.attrs.window for p in theirs] == [value]
        mine = _expanded_by_window(dasrust, value)
        assert [p.attrs.window for p in mine] == [loaded]
        with pytest.raises(refused):
            mine.get_contents()


class TestLeftAsTheyAre:
    """Refusals whose class differs, left as they are (H1d)."""

    def test_text_stop_on_a_time_grid(self):
        """The class differs: CoordError in dascore, TypeError in dasrust."""
        t0 = np.datetime64("2020-01-01T00:00:00", "ns")
        kwargs = dict(start=t0, stop="tomorrow", step=(1, 2))
        with pytest.raises(dascore.exceptions.CoordError, match="not an integer"):
            dascore.get_coord(**kwargs)
        with pytest.raises(TypeError, match="as a number"):
            dasrust.get_coord(**kwargs)

    def test_empty_duration_range(self):
        """No members in either; listing raises TimeOverflowError or TypeError."""
        bounds = ("10 seconds", "20 seconds")
        errors = {dascore: dascore.exceptions.TimeOverflowError, dasrust: TypeError}
        for dc, error in errors.items():
            time = np.arange(5) * np.timedelta64(1, "s")
            patch = dc.Patch(data=np.arange(5.0), coords={"time": time}, dims=("time",))
            view = dc.spool([patch]).select(time=bounds)
            assert len(view) == 0
            with pytest.raises(error):
                list(view)


def _edged(dc, labels, start, stop):
    """A manager of one dimension `x` and its cell edges."""
    coords = {"x": labels, "x_start": ("x", start), "x_stop": ("x", stop)}
    return dc.get_coord_manager(coords, dims=("x",))


def _labels(manager):
    """A manager's labels by coordinate name, as plain lists."""
    return {k: np.asarray(v.values).tolist() for k, v in manager.coord_map.items()}


def _text(count):
    return np.array([f"c{i:03d}" for i in range(count)])


def _split(dc, dim, labels=None):
    """The example patch in two halves along `dim`, its labels replaced."""
    patch = dc.get_example_patch()
    if labels is not None:
        patch = patch.update_coords(**{dim: labels(patch.coords.coord_size(dim))})
    middle = patch.coords.coord_size(dim) // 2
    cut = lambda span: patch.select(**{dim: span}, samples=True)  # noqa: E731
    return [cut((0, middle)), cut((middle, None))]


MB = dascore.units.get_quantity("MB")
# Calls dascore fails inside numpy or Python, and dasrust's answer or refusal:
# (call, dascore's exception, dasrust's exception class or its answer).
INTERNAL = {
    "text edges, a limit cleared": (
        lambda dc: _labels(
            _edged(
                dc, *(np.array(x) for x in (["b", "e"], ["a", "d"], ["c", "f"]))
            ).update(x_min=None)
        ),
        TypeError,
        {"x": ["b", "e"], "x_start": ["a", "d"], "x_stop": ["c", "f"]},
    ),
    "a dimension given anew beside its limit": (
        lambda dc: _labels(
            dc.get_coord_manager({"time": np.arange(3)}, dims=("time",)).update(
                time=("time", np.arange(3)), time_min=2
            )
        ),
        AttributeError,
        {"time": [2, 3, 4]},
    ),
    "text edges given beside a limit": (
        lambda dc: _edged(
            dc, np.array([1, 3]), np.array([0, 2]), np.array([2, 4])
        ).update(
            x_start=("x", np.array(["a", "b"])),
            x_stop=("x", np.array(["c", "d"])),
            x_min=2,
        ),
        AttributeError,
        dascore.exceptions.CoordError,
    ),
    "a text distance to xarray": (
        lambda dc: dc.spool(
            [dc.get_example_patch().update_coords(distance=_text(300))]
        ).io.to_xarray(),
        ValueError,
        dascore.exceptions.PatchConversionError,
    ),
    "a size chunk beside a text dimension": (
        lambda dc: dc.spool(
            [
                dc.get_example_patch()
                .rename_coords(distance="channel")
                .update_coords(channel=_text(300))
            ]
        ).chunk(time=1 * MB),
        TypeError,
        dascore.exceptions.ChunkError,
    ),
}


class TestInternalRefusals:
    """
    Calls dascore fails inside numpy or Python: dasrust answers or refuses its way.
    """

    @pytest.mark.parametrize("case", INTERNAL)
    def test_dasrusts_answer(self, case):
        """A numpy or Python error in dascore; dasrust's own answer or refusal."""
        call, theirs, ours = INTERNAL[case]
        assert isinstance(run(call, dascore).error, theirs)
        outcome = run(call, dasrust)
        if isinstance(ours, type):
            assert type(outcome.error) is ours
        else:
            assert outcome.error is None and outcome.value == ours


class TestPast64Bits:
    """Cell edges and float bounds past the 64-bit integer ranges."""

    def test_edges_moved_past_uint64(self):
        """Held as objects in dascore, refused in dasrust."""
        x = np.array([0, 5])
        moved = np.array([2**64 - 10, 2**64 - 5], dtype=np.uint64)
        edges = _edged(dascore, x, x - 1, x + 20).update(x=moved).coord_map["x_stop"]
        assert edges.values.dtype == object
        with pytest.raises(OverflowError):
            _edged(dasrust, x, x - 1, x + 20).update(x=moved)

    def test_edges_moved_wholly_past_int64(self):
        """The same uint64 edge, a ulonglong scalar in dascore and a uint64 one here."""
        x = np.array([2**63 - 100, 2**63 - 90, 2**63 - 80])
        moved = x.astype(np.uint64) + np.uint64(200)
        lows = [
            _edged(dc, x, x - 1, x + 1).update(x=moved).coord_map["x_stop"].min()
            for dc in (dascore, dasrust)
        ]
        assert lows[0] == lows[1] == 2**63 + 101
        assert (type(lows[0]), type(lows[1])) == (np.ulonglong, np.uint64)

    def test_a_grid_built_back_from_its_stop(self):
        """A step past an i128: ValidationError in dascore, OverflowError here."""
        kwargs = dict(stop=np.datetime64(0, "ns"), step=Fraction(2**120, 3), shape=(2,))
        with pytest.raises(ValidationError, match="exceeds the datetime64"):
            dascore.get_coord(**kwargs)
        with pytest.raises(OverflowError):
            dasrust.get_coord(**kwargs)

    def test_a_float_bound_past_uint64(self):
        """2e19 is 0 as numpy casts it on x86, so dascore keeps every label there;
        dasrust none.
        """
        kept = [
            len(
                dc.get_coord(data=np.array([0, 1, 2], dtype=np.uint64)).select(
                    (2e19, None)
                )[0]
            )
            for dc in (dascore, dasrust)
        ]
        x86 = platform.machine() in ("x86_64", "AMD64")
        assert kept == [3 if x86 else 0, 0]


class TestPlanContents:
    """Contents of chunked spools, which their patches agree on."""

    def test_a_dropped_rider_states_no_step(self):
        """
        A dropped rider's `lat_step` stays in dascore's contents, none in dasrust's.
        """

        def columns(dc):
            first, second = _split(dc, "time")
            count = first.shape[0]
            first = first.update_coords(lat=("distance", np.linspace(10, 11, count)))
            second = second.update_coords(lat=("distance", np.linspace(20, 21, count)))
            merged = dc.spool([first, second]).chunk(time=None, conflict="drop")
            assert "lat" not in merged[0].coords.coord_map
            return [x for x in merged.get_contents().columns if x.startswith("lat")]

        assert [columns(dc) for dc in (dascore, dasrust)] == [["lat_step"], []]

    def test_a_shared_duration_attr_is_stated(self):
        """Merged patches keep a duration attr dascore's contents drop."""
        span = np.timedelta64(1, "s")

        def stated(dc):
            spool = dc.spool([p.update_attrs(span=span) for p in _split(dc, "time")])
            merged = spool.chunk(time=None)
            assert merged[0].attrs.span is not None
            contents = merged.get_contents()
            return contents["span"].tolist() if "span" in contents else None

        assert [stated(dc) for dc in (dascore, dasrust)] == [None, [span]]

    def test_windows_after_an_uneven_run(self):
        """
        Windows of a patch whose second run is uneven end, in dasrust's contents,
        a tick short of the next window with no step, where dascore's end at
        the last label with the grid's step; the patches agree.
        """

        def holed(dc):
            patch = dc.get_example_patch()
            first = patch.select(time=(0, 100), samples=True)
            second = patch.select(time=(200, 300), samples=True)
            labels = second.coords.get_array("time").copy()
            labels[1] = labels[0] + (labels[1] - labels[0]) / 3
            second = second.update_coords(time=labels)
            joined = dc.spool([first, second]).concatenate(time=None)[0]
            return dc.spool([joined]).chunk(time=0.1)

        start = dascore.get_example_patch().get_coord("time").min()
        ends, steps = {}, {}
        for dc in (dascore, dasrust):
            rows = holed(dc).get_contents()
            ends[dc] = [(x - start) / np.timedelta64(1, "ns") for x in rows["time_max"]]
            steps[dc] = [None if pd.isna(x) else x for x in rows["time_step"]][4:]
        assert ends[dascore][4:7] == [896e6, 996e6, 1096e6]
        assert ends[dasrust][4:7] == [900e6 - 1, 1000e6 - 1, 1100e6 - 1]
        ms = pd.Timedelta(4, "ms")
        assert steps == {dascore: [None, ms, ms, ms], dasrust: [None] * 4}
        both(lambda dc: list(holed(dc)))


class TestIndexWrites:
    """An update of an index that cannot be written."""

    def test_an_index_that_cannot_be_written_is_named(self, tmp_path):
        """SQLite's OperationalError in dascore, its message alone; dasrust's
        InvalidIndexError names the index first.
        """
        refused = "attempt to write a readonly database"
        for dc in (dascore, dasrust):
            root = tmp_path / dc.__name__
            patch = dascore.get_example_patch()
            patch.io.write(root / "a.h5", "DASDAE")
            dc.spool(root).update(progress=None)
            (index,) = root.glob(".*_index.sqlite3")
            patch.io.write(root / "b.h5", "DASDAE")
            paths = [*root.iterdir(), root]
            for path in paths:
                path.chmod(0o555 if path.is_dir() else 0o444)
            try:
                if os.access(root, os.W_OK):
                    pytest.skip("the filesystem lets a read-only directory be written")
                if dc is dascore:
                    with pytest.raises(sqlite3.OperationalError, match=f"^{refused}$"):
                        dc.spool(root).update(progress=None)
                    continue
                named = re.escape(f"Cannot write the index {index}: {refused}")
                invalid = dascore.exceptions.InvalidIndexError
                with pytest.raises(invalid, match=f"^{named}$"):
                    dc.spool(root).update(progress=None)
            finally:
                for path in paths:
                    path.chmod(0o755 if path.is_dir() else 0o644)


class TestIndexMtimes:
    """A file whose mtime passes 2262, the last nanosecond an int64 counts."""

    def test_skipped(self, tmp_path):
        """OverflowError writing it in dascore's update; dasrust's leaves it out."""
        for dc in (dascore, dasrust):
            root = tmp_path / dc.__name__
            patch = dascore.get_example_patch()
            for name in ("a.h5", "b.h5"):
                patch.io.write(root / name, "DASDAE")
            os.utime(root / "b.h5", ns=(2**63 + 3_600_000_000_000,) * 2)
            if (root / "b.h5").stat().st_mtime_ns < 2**63:
                pytest.skip("the filesystem keeps no such time")
            if dc is dascore:
                with pytest.raises(OverflowError, match="SQLite INTEGER"):
                    dc.spool(root).update(progress=None)
                continue
            spool = dc.spool(root).update(progress=None)
            assert [
                os.path.basename(x) for x in spool.get_contents()["source_path"]
            ] == ["a.h5"]
