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
import pytest
from dascore.exceptions import CoordError, CoordMergeError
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
    """dasrust spells a coordinate's units as it makes it."""

    def test_rounded_exponents_keep_their_order(self):
        """A rounded exponent is spelled in the first order met, which
        dascore keeps in a cache. Where units in another order were
        simplified before, dascore, which waits for `unit_str`, spells
        those first, and dasrust the coordinate's own.
        """
        units = dascore.units

        def spelled(dc):
            for found in vars(units.get_registry()._cache).values():
                found.clear()
            units.get_registry()._base_units_cache.clear()
            for name in dir(units):
                getattr(getattr(units, name), "cache_clear", lambda: None)()
            units.get_factor_and_unit("s**(1/3)*m", simplify=True)
            units._unit_to_str.cache_clear()
            coord = dc.get_coord(data=np.array([1.0]), units="m*s**(1/3)")
            return coord.simplify_units().unit_str, coord.unit_str

        first = "s ** 0.3333333333333333 * m ** 1"
        own = "m ** 1 * s ** 0.3333333333333333"
        assert spelled(dascore) == (first, first)
        assert spelled(dasrust) == (own, own)

    def test_a_string_is_hashed_once(self):
        """What pint says as it hashes a string's quantity comes once, and
        the same units without a value are one.
        """

        def warned(dc):
            with warnings.catch_warnings(record=True) as found:
                warnings.simplefilter("always")
                for _ in range(2):
                    dc.get_coord(data=np.arange(2.0), units="20000 dB")
            return sum("overflow" in str(x.message) for x in found)

        assert (warned(dascore), warned(dasrust)) == (2, 1)

        def joined(dc):
            first = dc.get_coord(data=np.arange(2.0), units="nan dB")
            second = dc.get_coord(data=np.arange(2.0) + 2, units="nan dB")
            return dc.core.coords.concat_coords(first, second)

        assert len(joined(dasrust)) == 4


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
    return dc.core.get_coord(start=100, step=np.int8(100), shape=(3,))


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
        made = run(_int8_overflow, dasrust)
        assert isinstance(made.error, OverflowError) and not made.warnings
        take_ledger()
        both(_int8_overflow)
        assert take_ledger() == {"integer overflow": 1}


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
        """Its files are reported, where dascore raises PermissionError, and with
        Python 3.14 leaves them out without a word.
        """
        locked = walked / "locked"
        locked.mkdir()
        (locked / "f.h5").write_bytes(b"x")
        locked.chmod(0o444)
        try:
            if os.access(locked, os.X_OK):
                pytest.skip("a locked folder can be searched here")
            out = _report(walked)
        finally:
            locked.chmod(0o755)
        if sys.version_info < (3, 14):
            assert out["dascore"].error[0] is PermissionError
        else:
            assert out["dascore"].value == 1 and not out["dascore"].warnings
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
        patch = dascore.get_example_patch().select(time=(0, 5), samples=True)
        patch.io.write(source / "000.pkl", "PICKLE")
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

    def test_a_span_on_uneven_dates(self):
        """Dasrust refuses to count them, dascore only to read them."""

        def picked(dc):
            time = np.array([0, 2, 5, 9], "M8[s]")
            patch = dc.Patch(np.zeros(4), coords={"time": time}, dims=("time",))
            return dc.spool([patch]).select(time=(np.timedelta64(2, "s"), None))

        assert len(picked(dascore)) == 0
        with pytest.raises(TypeError, match="float"):
            len(picked(dasrust))
        assert isinstance(both(lambda dc: list(picked(dc))).error, TypeError)

    def test_times_stay_times_beside_numbers(self):
        """
        Where a pattern leaves the patch holding `x` as times and drops the
        one of numbers, a relative range's ends in the contents are times,
        where dascore's are integers of nanoseconds.
        """
        time = np.datetime64("2024-01-01", "ns") + np.arange(5) * np.timedelta64(1, "s")

        def ends(dc):
            made = [
                dc.Patch(data=np.zeros(5), coords={"x": x}, dims=("x",), attrs=attrs)
                for x, attrs in ((np.arange(5.0), {"tag": "a"}), (time, {"tag": "b"}))
            ]
            spool = dc.spool(made).select(tag=re.compile("b"))
            spool = spool.select(x=(np.timedelta64(1, "s"), None), relative=True)
            return spool.get_contents()[["x_min", "x_max"]].iloc[0].tolist()

        kept = [pd.Timestamp(time[1]), pd.Timestamp(time[4])]
        assert ends(dascore) == [x.value for x in kept]
        assert ends(dasrust) == kept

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


class TestLeftToDascore:
    """Steps of a spool that dasrust refuses, naming the way through dascore."""

    @pytest.mark.parametrize("where", ["memory", "directory"])
    def test_shared_grid_and_outer_join(self, tmp_path, where):
        """The line each refusal gives does what dascore does alone."""
        start, step = np.datetime64("2024-01-02", "ns"), np.timedelta64(10, "ms")
        patches = []
        for name, late, count in (("a", 0, 20), ("b", 3, 18), ("c", 41, 15)):
            time = start + np.timedelta64(late, "ms") + np.arange(count) * step
            coords = {"node": np.array([name]), "time": time}
            data = np.arange(float(count))[None]
            patches.append(dascore.Patch(data=data, coords=coords, dims=tuple(coords)))
            patches[-1].io.write(tmp_path / f"{name}.h5", "DASDAE")

        def spool(dc):
            if where == "memory":
                return dc.spool(patches)
            return dc.spool(tmp_path).update(progress=None)

        def through(refused, spool):
            """What the line in a refusal's message makes of a spool."""
            with pytest.raises(NotImplementedError) as error:
                refused(spool)
            line = re.search(r"dasrust\.spool\(.+\)(?=\.$)", str(error.value))[0]
            return eval(line, {"dasrust": dasrust, "dascore": dascore, "spool": spool})

        shared = lambda x: x.snap_coords("time", shared=True)  # noqa: E731
        outer = lambda x: x.concatenate(node=None, join="outer")  # noqa: E731
        (want,) = outer(shared(spool(dascore)))
        (made,) = through(outer, through(shared, spool(dasrust)))
        assert isinstance(made, dasrust.Patch)
        assert made.coords == want.coords and made.shape == (3, 20)
        np.testing.assert_array_equal(made.data, want.data)

    def test_other_joins(self):
        """`exact` is what a concatenation is; any other word is refused alike."""

        def run(join):
            spool = lambda dc: dc.get_example_spool("random_das", length=2)  # noqa: E731
            return both(lambda dc: spool(dc).concatenate(wave=None, join=join))

        assert run("exact").error is None
        assert "join must be 'exact'" in str(run("inner").error)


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

    @pytest.mark.parametrize("verb", ["cut", "select"])
    def test_windows_after_positions_of_a_fill(self, verb):
        """Eight of ten filled samples: windows of all leave dascore six."""

        def cut(dc):
            patches = [
                dc.Patch(x, coords={"x": x}, dims=("x",))
                for x in (np.arange(4), np.arange(6, 10))
            ]
            filled = dc.spool(patches).fill_gaps(x=None, fill_value=-1)
            view = filled.select(x=(1, -1), samples=True)
            (whole,), (piece,) = view, getattr(view, verb)(x=[[0, 9]])
            return whole.data.tolist(), piece.data.tolist()

        kept = [1, 2, 3, -1, -1, 6, 7, 8]
        assert cut(dasrust) == (kept, kept)
        assert cut(dascore) == (kept, kept[1:-1])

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

    @pytest.mark.parametrize("beside", [False, True])
    def test_a_chunk_beside_an_output_of_no_step(self, beside):
        """Whether dascore joins two patches depends on a third."""
        labels = np.arange(9) * 0.1
        channels = [np.append(labels[:8], 0.82), labels]
        if beside:
            channels.append(np.where(np.arange(9) == 5, 0.52, labels))

        def merged(dc):
            patches = [
                dc.Patch(
                    data=np.zeros((9, 4)),
                    coords={"channel": x, "time": np.arange(4.0) + 4 * k},
                    dims=("channel", "time"),
                )
                for k, x in enumerate(channels)
            ]
            spool = dc.spool(patches).select(channel=(0.15, 0.75))
            return [p.shape for p in spool.chunk(channel=None).chunk(time=None)]

        assert merged(dasrust) == [(6, 4)] * len(channels)
        assert merged(dascore) == ([(6, 8), (6, 4)] if beside else [(6, 4)] * 2)

    def test_samples_beside_an_output_of_no_step(self):
        """The contents say what a selection by samples left, as a patch does."""

        def left(dc):
            patches = [
                dc.Patch(
                    data=np.zeros((len(x), 3)),
                    coords={"x": x, "time": np.arange(3) + 3 * k},
                    dims=("x", "time"),
                )
                for k, x in enumerate([np.arange(5) * 0.1, np.array([20.0])])
            ]
            cut = dc.spool(patches).chunk(x=None).select(x=(1, 4), samples=True)
            x = cut[0].get_array("x")
            ends = cut.get_contents()[["x_min", "x_max"]].iloc[0].tolist()
            return ends, [x[0], x[-1]]

        ends, loaded = left(dasrust)
        assert ends == loaded == both(lambda dc: left(dc)[1]).value
        assert left(dascore)[0] == [0.0, 0.4]

    def test_a_reversed_relative_range_of_files(self, tmp_path):
        """Dascore's contents start a sample late once a range is reversed."""
        start = np.datetime64("2024-01-01", "ns")
        ms = np.timedelta64(1, "ms")

        def left(dc):
            folder = tmp_path / dc.__name__
            folder.mkdir()
            patch = dc.Patch(
                np.arange(6), {"time": start + np.arange(6) * ms}, ("time",)
            )
            dc.write(patch, folder / "0.h5", "DASDAE")
            cut = dc.spool(folder).update().select(time=(ms, 4 * ms), relative=True)
            turned = cut.snap_coords(reverse=True)
            ends = turned.get_contents()[["time_min", "time_max"]].iloc[0].tolist()
            return ends, ((turned[0].get_array("time") - start) / ms).tolist()

        (ends, loaded), (theirs, same) = left(dasrust), left(dascore)
        assert loaded == same == [4, 3, 2, 1]
        assert ends == [start + ms, start + 4 * ms]
        assert theirs == [start + 2 * ms, start + 4 * ms]

    def test_overlapping_patches_joined_twice(self):
        """
        A chunk leaves out what two patches hold twice; dascore's keeps it
        after a range and two concatenations.
        """

        def joined(dc, times, ends=(1, 5)):
            patches = [
                dc.Patch(np.arange(4) + k, {"time": np.arange(4) + k}, ("time",))
                for k in (0, 2)
            ]
            spool = dc.spool(patches).select(time=ends)
            for _ in range(times):
                spool = spool.concatenate(time=None)
            (patch,) = spool.chunk(time=None)
            return patch.get_array("time").tolist()

        assert both(joined, 1).value == joined(dasrust, 2) == [1, 2, 3, 4, 5]
        assert joined(dascore, 2) == [1, 2, 3, 2, 3, 4, 5]
        assert both(joined, 2, (None, None)).value == list(range(6))

    def test_a_relative_range_to_the_last_integer(self):
        """Dascore passes the last int64 where it cuts a concatenation."""
        last = np.iinfo("int64").max

        def left(dc):
            time = last - np.arange(4)[::-1]
            spool = dc.spool(dc.Patch(np.arange(4), {"time": time}, ("time",)))
            cut = spool.concatenate(time=None).select(time=(1, None), relative=True)
            return [p.get_array("time").tolist() for p in cut]

        assert left(dasrust) == [[last - 2, last - 1, last]]
        with pytest.raises(CoordError):
            left(dascore)

    def test_one_sample_of_what_a_flag_kept(self):
        """
        A range of one sample, planned again: dascore counts the stretch's
        labels from its own first, by the file's fraction of a tick.
        """
        start = np.datetime64("2024-01-01", "ns")

        def found(dc):
            time = dc.get_coord(start=start, step=Fraction(1, 300), shape=(30,))
            flag = np.arange(30) > 3
            coords = {"time": time, "flag": ("time", flag * 1)}
            patch = dc.Patch(np.arange(30), coords=coords, dims=("time",))
            kept = dc.spool(patch).select(flag=(1, 1)).chunk(time=None)
            labels = enumerate(time.values[flag], start=4)
            ranges = {k: kept.select(time=(x, x)) for k, x in labels}
            return [k for k, one in ranges.items() if len(one.chunk(time=None))]

        assert found(dasrust) == list(range(4, 30))
        assert found(dascore) == [k for k in range(4, 30) if k % 3]

    @pytest.mark.parametrize(
        "plan", [{"time": None}, {"time": 0.04, "keep_partial": True}]
    )
    @pytest.mark.parametrize("files", [False, True])
    def test_a_fill_of_every_nth_sample(self, files, plan, tmp_path):
        """
        A fill keeps every sample a rider left, on its label; dascore's loses
        some where they start at another part of a nanosecond than the patch.
        """
        time = (
            np.datetime64("2024-01-01", "ns") + (np.arange(1, 25) * 10**9 + 150) // 300
        )
        rider = np.arange(1, 25) % 2

        def filled(dc):
            coords = {"time": time, "r": ("time", rider)}
            patch = dc.Patch(np.arange(1.0, 25), coords, ("time",))
            spool = dc.spool(patch)
            if files:
                folder = tmp_path / dc.__name__
                folder.mkdir()
                dc.write(patch, folder / "0.h5", "DASDAE")
                spool = dc.spool(folder).update()
            left = spool.select(r=(0, 0)).chunk(**plan)
            (patch,) = left.fill_gaps(time=None)
            kept = ~np.isnan(patch.data)
            return patch.get_array("time")[kept], patch.data[kept]

        labels, data = filled(dasrust)
        assert data.tolist() == list(range(2, 25, 2))
        np.testing.assert_array_equal(labels, time[1::2])
        assert len(filled(dascore)[1]) < 12

    def test_overlapping_windows_of_overlapping_windows(self):
        """
        Pieces whose labels round a step of half a tick: dascore counts them
        by the rounded step, and refuses where it then misses one.
        """

        def windows(dc):
            ticks = np.round(np.arange(58) * 1e9 / 1024).astype("m8[ns]")
            time = np.datetime64("2024-01-01", "ns") + ticks
            spool = dc.spool(dc.Patch(np.arange(58), {"time": time}, ("time",)))
            for length in (0.004882812, 0.005859375):
                spool = spool.chunk(time=length, overlap=0.00390625, keep_partial=True)
            return spool

        with pytest.raises(CoordMergeError):
            list(windows(dascore))
        spool = windows(dasrust)
        firsts = [*range(0, 54, 2), *range(1, 54, 2)]
        held = [list(range(k, min(k + 6, 57 + k % 2))) for k in firsts]
        assert [p.data.tolist() for p in spool] == held
        ends = [(x.min(), x.max()) for x in (p.get_array("time") for p in spool)]
        contents = spool.get_contents()
        assert ends == list(
            zip(contents["time_min"], contents["time_max"], strict=True)
        )

    def test_a_lone_integer_beside_two_steps(self):
        """Dascore divides by the step of a lone sample between two steps."""

        def windows(dc):
            parts = [[0, 100, 200], [5000, 5101, 5202], [9000]]
            patches = [dc.Patch(np.arange(len(x)), {"x": x}, ("x",)) for x in parts]
            chunked = dc.spool(patches).chunk(x=250, keep_partial=True)
            return [p.get_array("x").tolist() for p in chunked]

        with pytest.raises(ZeroDivisionError):
            windows(dascore)
        assert windows(dasrust) == [[0, 100, 200], [5000, 5101, 5202], [9000]]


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


class TestStepPastU64:
    """A grid's Python-int step past u64."""

    @pytest.mark.parametrize("step", [1 << 64, 1 << 70])
    def test_refused_naming_int64(self, step):
        """Both refuse a grid of two samples; dascore's text names object."""
        for dc, kind in ((dascore, "object"), (dasrust, "int64")):
            with pytest.raises(ValidationError, match=f"exceeds the {kind} range"):
                dc.get_coord(start=0, step=step, shape=(2,))

    @pytest.mark.parametrize("ends", [{"shape": (1,)}, {"shape": (2,)}, {"stop": 0}])
    def test_the_least_step(self, ends):
        """DASRust refuses it for one sample too, which dascore makes."""
        given = {"start": np.int8(1), "step": -(1 << 127)} | ends
        with pytest.raises(ValidationError, match="exceeds the int8 range"):
            dasrust.get_coord(**given)
        if ends != {"shape": (2,)}:
            assert len(dascore.get_coord(**given)) == 1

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

    @pytest.mark.parametrize(
        "start, step, count",
        [(np.uint64(2**64 - 1), -1, 4), (np.int64(-(2**63)), 2**64 - 1, 2)],
    )
    def test_a_grid_at_the_ends(self, start, step, count):
        """Dascore makes the grid, but not its labels."""
        theirs, ours = (
            dc.get_coord(start=start, step=step, shape=(count,))
            for dc in (dascore, dasrust)
        )
        assert theirs.data_id == ours.data_id
        with pytest.raises(OverflowError):
            _ = theirs.values
        wanted = [int(start) + k * step for k in range(count)]
        assert ours.values.tolist() == wanted
        assert (int(ours.min()), int(ours.max())) == (min(wanted), max(wanted))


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
        """The labels wrap in dascore; dasrust refuses and says what to do."""
        with pytest.raises(OverflowError) as info:
            _shifted_past_int8(dasrust)
        said = (
            "add overflows int8; convert the coordinate, with its units, to int64 first"
        )
        assert str(info.value) == said
        assert _shifted_past_int8(dascore)[-1] < 0

    def test_a_span_on_numbers_past_nanoseconds(self):
        """Dascore refuses it as the spool is counted, dasrust as it is read."""

        def left(dc):
            labels = {"x": 10_000_000_000 + np.arange(4)}
            spool = dc.spool(dc.Patch(np.arange(4), labels, ("x",)))
            return spool.select(x=(None, np.timedelta64(-2, "s")), relative=True)

        with pytest.raises(OverflowError):
            len(left(dascore))
        assert len(left(dasrust)) == len(left(dasrust).get_contents()) == 1
        for dc in (dascore, dasrust):
            with pytest.raises(OverflowError):
                list(left(dc))

    @pytest.mark.parametrize(
        "labels",
        [
            np.array([-100, 100], np.int8),
            np.array([-30_000, 30_000], np.int16),
            np.array([-(2**62), 2**62], np.int64),
        ],
    )
    def test_inferred_spacings(self, labels):
        """The spacings labels infer their grid from overflow too, refused;
        converted to int64 as the error says, they are dascore's.
        """
        with pytest.raises(OverflowError, match="subtract overflows"):
            dasrust.get_coord(data=labels)
        if labels.dtype != np.int64:
            both(lambda dc: dc.get_coord(data=labels.astype(np.int64)))

    def test_counted(self):
        """The comparator counts a refusal beside dascore's wrap."""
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


def _edged(dc, labels, start, stop):
    """A manager of one dimension `x` and its cell edges."""
    coords = {"x": labels, "x_start": ("x", start), "x_stop": ("x", stop)}
    return dc.get_coord_manager(coords, dims=("x",))


def _labels(manager):
    """A manager's labels by coordinate name, as plain lists."""
    return {k: np.asarray(v.values).tolist() for k, v in manager.coord_map.items()}


def _text(count):
    return np.array([f"c{i:03d}" for i in range(count)])


MB = dascore.units.get_quantity("MB")


def _durations(dc, *bounds):
    """The patches a value range leaves of a spool of durations."""
    time = np.arange(5) * np.timedelta64(1, "s")
    patch = dc.Patch(data=np.arange(5.0), coords={"time": time}, dims=("time",))
    view = dc.spool([patch]).select(time=bounds)
    assert len(view) == 0
    return list(view)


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
    "a range past a spool's durations": (
        lambda dc: _durations(dc, np.timedelta64(10, "s"), np.timedelta64(20, "s")),
        TypeError,
        [],
    ),
    "a range past a spool's durations as text": (
        lambda dc: _durations(dc, "10 seconds", "20 seconds"),
        dascore.exceptions.TimeOverflowError,
        [],
    ),
    "a text distance to xarray": (
        lambda dc: dc.spool(
            [dc.get_example_patch().update_coords(distance=_text(300))]
        ).io.to_xarray(),
        ValueError,
        dascore.exceptions.PatchConversionError,
    ),
    "a cut along nothing but text": (
        lambda dc: dc.spool(
            [dc.Patch(np.zeros(3), coords={"channel": _text(3)}, dims=("channel",))]
        ).cut(channel=[[None, None]]),
        ValueError,
        dascore.exceptions.ParameterError,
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

    def test_windows_after_an_uneven_run(self):
        """
        Windows of a patch whose second run is uneven state the last label
        each holds, and the grid's step past the run.
        """

        def holed(dc):
            patch = dc.get_example_patch()
            first = patch.select(time=(0, 100), samples=True)
            second = patch.select(time=(200, 300), samples=True)
            labels = second.coords.get_array("time").copy()
            labels[1] = labels[0] + (labels[1] - labels[0]) / 3
            second = second.update_coords(time=labels)
            joined = dc.spool([first, second]).concatenate(time=None)[0]
            spool = dc.spool([joined]).chunk(time=0.1)
            return spool.get_contents(), list(spool)

        both(holed)

    @pytest.mark.parametrize("riders", [float, str])
    def test_a_patch_of_one_sample_of_a_fill(self, riders):
        """Dascore states a rider of one sample as unknown, or not at all."""

        def lows(dc):
            coords = {"x": np.array([4.0]), "r": ("x", np.array([3]).astype(riders))}
            spool = dc.spool([dc.Patch(np.zeros(1), coords=coords, dims=("x",))])
            filled = spool.fill_gaps(x=None)
            assert "r" in filled[0].coords.coord_map
            return filled.get_contents().get("r_min", pd.Series(dtype=object)).tolist()

        assert lows(dasrust) == [riders(3)]
        assert pd.isnull(lows(dascore)).all()

    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    def test_a_cut_of_float32_labels(self, dtype):
        """Dascore leaves out a sample whose label single precision rounds."""
        x = (np.arange(18) * 0.35).astype(dtype)
        held = {}
        for dc in (dascore, dasrust):
            patches = [
                dc.Patch(np.zeros(len(part)), coords={"x": part}, dims=("x",))
                for part in (x[:8], x[7:])
            ]
            spool = dc.spool(patches)
            (whole,) = spool.chunk(x=None).select(x=(1.2, 4.4))
            assert whole.shape == (9,)
            held[dc] = [p.shape[0] for p in spool.cut(x=[[1.2, 4.4]])]
        assert held[dasrust] == [9]
        assert held[dascore] == ([4, 4] if dtype == "float32" else [9])

    @pytest.mark.parametrize("reverse", [True, False])
    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    def test_a_reversed_snap_of_a_filled_float32(self, dtype, reverse):
        """DASRust states the end the fill stated, dascore the patch's own."""
        held, tops = {}, set()
        for dc in (dascore, dasrust):
            patches = [
                dc.Patch(np.zeros(2), coords={"x": np.array(x, dtype)}, dims=("x",))
                for x in ([2.45, 2.8], [3.5, 3.85])
            ]
            spool = dc.spool(patches).fill_gaps(x=None)
            spool = spool.snap_coords("x", reverse=True) if reverse else spool
            (patch,) = spool
            top = float(patch.get_array("x").max())
            tops.add(top)
            stated = float(spool.get_contents()["x_max"].iloc[0]) == top
            held[dc] = (stated, len(spool.select(x=(top, None))))
        assert len(tops) == 1
        float64 = dtype == "float64"
        assert held[dasrust] == ((True, 1) if float64 else (False, 0))
        assert held[dascore] == ((True, 1) if float64 or reverse else (False, 0))

    def test_a_concatenation_of_steps_of_zero(self):
        """Contents and gaps go by the step of the members, in dascore by none."""

        def told(dc, *labels):
            coords = [dc.get_coord(data=[label], step=0) for label in labels]
            patches = [dc.Patch(np.zeros(1), {"z": z}, ("z",)) for z in coords]
            joined = dc.spool(patches).concatenate(z=None)
            assert joined[0].get_coord("z").step is None
            return joined.get_contents()["z_step"][0], len(joined.get_gaps("z"))

        assert told(dasrust, 3, 3) == (0, 0)
        assert told(dasrust, 3, 4)[1] == 1
        assert pd.isnull(told(dascore, 3, 3)[0])
        assert told(dascore, 3, 4)[1] == 0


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
