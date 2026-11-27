"""
Spool rows of the files the kernels read load natively: each row's patch
is made of the engine's metadata and a lazy array of the stored array,
with no call of dascore's resolver or reader, and equals the patch
dascore's read of the row gives (native readers off), its source included.
"""

import os
import shutil
import sqlite3
import warnings
from dataclasses import asdict, replace
from pathlib import Path

import dascore
import h5py
import numpy as np
import pytest
from dascore.io.core import FiberIO
from dascore.io.index.catalog import FileResolver
from dascore.utils.downloader import fetch
from pydantic import ConfigDict, model_validator

import daso3
from boundary import assert_same, run
from h5edits import edited
from parity import NATIVE_FILES, counted

NOKIA = "nokia_ofdr_downsampled_1.h5"


class WatchedAttrs(dascore.PatchAttrs):
    """Attrs whose validator warns, and names the data id and the
    max_shift it was validated with.
    """

    @model_validator(mode="before")
    @classmethod
    def _watched(cls, data):
        warnings.warn("validated", UserWarning, stacklevel=2)
        shift = dascore.get_config().max_shift
        return {**data, "tag": f"{data.get('data_id', '')}|{shift}"}


class StrictAttrs(dascore.PatchAttrs):
    """Attrs refusing every extra."""

    model_config = ConfigDict(extra="forbid")


def _two_spans(h5):
    """A Nokia mask of two channel spans, whose patches are keyed by place."""
    dx = dascore.scan(fetch(NOKIA))[0].coords["distance"].step
    h5["data"].attrs["masked"] = np.array(
        [[0.5 * dx, 200.5 * dx], [1000.5 * dx, 1300.5 * dx]]
    )


@pytest.fixture
def folder(tmp_path):
    """A file of each format a kernel reads, files of patches keyed by name
    and by place, a DASDAE file of times a quarter step off their grid, and
    one of two patches in a hive folder.
    """
    for name in (*NATIVE_FILES, "prodml_fbe_1.h5"):
        (tmp_path / name).hardlink_to(fetch(name))
    edited(tmp_path, NOKIA, _two_spans)
    patch = dascore.get_example_patch()
    time = patch.get_coord("time")
    times = time.values.copy()
    times[5] += time.step / 4
    dascore.write(patch.update_coords(time=times), tmp_path / "off.h5", "DASDAE")
    later = patch.update_coords(time_min=time.max() + time.step)
    (tmp_path / "station=S1").mkdir()
    two = tmp_path / "station=S1" / "two.h5"
    dascore.write(dascore.spool([patch, later]), two, "DASDAE")
    return tmp_path


def _rows(spool, native: bool, take=iter):
    """Each row's patch and every field of its source, its byte layout
    included, read natively or by dascore, as `take` hands them out.
    """
    with daso3.native_readers(native):
        return run(lambda: [(p, asdict(p._source)) for p in take(spool)])


def _refused(*args, **kwargs):
    raise AssertionError("a row was read through dascore")


def _natively(monkeypatch):
    """Refuse every read through dascore's resolver or reader."""
    monkeypatch.setattr(FileResolver, "resolve", _refused)
    monkeypatch.setattr(FiberIO, "read", _refused)


class TestNativeRows:
    """Rows as dascore's read of them gives, read natively."""

    @pytest.mark.parametrize(
        "config", [{}, {"max_shift": 0.3}, {"patch_provenance": "disabled"}]
    )
    def test_as_dascore_reads(self, folder, monkeypatch, config):
        """Every row of a directory, its spool opened under a config still
        held or not.
        """
        with dascore.config_context(**config):
            spool = daso3.spool(folder).update(progress=None)
        kept = {k: v for k, v in config.items() if k != "max_shift"}
        with dascore.config_context(**kept):
            expected = _rows(spool, native=False)
            _natively(monkeypatch)
            actual = _rows(spool, native=True)
        assert expected.error is None and len(expected.value) == 26
        assert_same(expected, actual)

    def test_file_spools(self, folder, monkeypatch):
        """A spool of each file, named relative to the working directory,
        its rows' sources anchored.
        """
        monkeypatch.chdir(folder)
        spools = [daso3.spool(p.name) for p in sorted(folder.iterdir()) if p.is_file()]
        expected = [_rows(spool, native=False) for spool in spools]
        _natively(monkeypatch)
        for spool, rows in zip(spools, expected, strict=True):
            assert_same(rows, _rows(spool, native=True))

    def test_place_keyed_rows_read_whole(self, folder, monkeypatch):
        """Under a selection, rows keyed by place read their whole source,
        the selection then applied exactly.
        """
        spool = daso3.spool(folder).update(progress=None)
        spool = spool.select(source_path=f"edited_{NOKIA}")
        spool = spool.select(distance=(10, 150), samples=True)
        expected = _rows(spool, native=False)
        _natively(monkeypatch)
        actual = _rows(spool, native=True)
        assert expected.error is None and len(expected.value) == 2
        assert_same(expected, actual)

    @pytest.mark.parametrize(
        "query",
        [
            {"distance": (5, 100)},
            {"time": ("2016-03-08T17:40:35", "2023-04-26T16:30:00")},
        ],
        ids=["distance", "time"],
    )
    def test_trimmed_rows(self, folder, monkeypatch, query):
        """Rows a value range trims read natively, cut as dascore's read
        cuts them.
        """
        spool = daso3.spool(folder).update(progress=None).select(**query)
        expected = _rows(spool, native=False)
        _natively(monkeypatch)
        actual = _rows(spool, native=True)
        assert expected.error is None and len(expected.value) > 5
        assert_same(expected, actual)

    @pytest.mark.filterwarnings("ignore:validated:UserWarning")
    @pytest.mark.parametrize("config", [{}, {"patch_provenance": "disabled"}])
    @pytest.mark.parametrize(
        "query", [{"distance": (5, 100)}, {"distance": (-1e9, 1e9)}], ids=["cut", "all"]
    )
    def test_trimmed_attrs(self, tmp_path, monkeypatch, config, query):
        """A trimmed row's attrs validate as often as in dascore's trimmed
        read and state its ids, a range covering the whole row too.
        """
        patch = dascore.get_example_patch()
        attrs = WatchedAttrs(**patch.attrs.model_dump())
        dascore.write(patch.update(attrs=attrs), tmp_path / "watched.h5", "DASDAE")
        spool = daso3.spool(tmp_path).update(progress=None).select(**query)
        with dascore.config_context(**config):
            expected = _rows(spool, native=False)
            _natively(monkeypatch)
            actual = _rows(spool, native=True)
        assert expected.error is None and len(expected.value) == 1
        assert_same(expected, actual)

    def test_file_split_since(self, tmp_path):
        """A row whose file has split into more patches since it was indexed
        is refused, as dascore's read refuses it.
        """
        folder = tmp_path / "folder"
        folder.mkdir()
        shutil.copy(fetch(NOKIA), folder / "n.h5")
        spool = daso3.spool(folder).update(progress=None)
        shutil.copy(edited(tmp_path, NOKIA, _two_spans), folder / "n.h5")
        expected = _rows(spool, native=False)
        assert expected.error is not None
        assert_same(expected, _rows(spool, native=True))

    @pytest.mark.filterwarnings("ignore:validated:UserWarning")
    def test_attrs_validators(self, tmp_path, monkeypatch):
        """An attrs class's validators run as often as in dascore's read,
        under its config, and see the ids it stamps: a DASDAE file stating
        its ids, its times snapped under the spool's max_shift.
        """
        patch = dascore.get_example_patch()
        time = patch.get_coord("time")
        times = time.values.copy()
        times[5] += time.step / 4
        attrs = WatchedAttrs(**patch.attrs.model_dump())
        watched = patch.update_coords(time=times).update(attrs=attrs)
        dascore.write(watched, tmp_path / "watched.h5", "DASDAE")
        with dascore.config_context(max_shift=0.3):
            spool = daso3.spool(tmp_path).update(progress=None)
        expected = _rows(spool, native=False)
        _natively(monkeypatch)
        actual = _rows(spool, native=True)
        assert expected.value[0][0].attrs.tag.endswith("|0.3")
        assert_same(expected, actual)

    def test_file_refusing_extras_since(self, tmp_path):
        """A row whose file now holds attrs of a class refusing extras is
        refused, as dascore's read refuses the names it stamps over.
        """
        folder = tmp_path / "folder"
        folder.mkdir()
        patch = dascore.get_example_patch()
        dascore.write(patch, folder / "p.h5", "DASDAE")
        spool = daso3.spool(folder).update(progress=None)
        strict = patch.update(attrs=StrictAttrs(tag="strict"))
        dascore.write(strict, tmp_path / "strict.h5", "DASDAE")
        shutil.copy(tmp_path / "strict.h5", folder / "p.h5")
        expected = _rows(spool, native=False)
        assert expected.error is not None
        assert_same(expected, _rows(spool, native=True))


# The native files whose later members of a run are made from their index
# rows, the run's first two read from their files (the second checks what
# the first gave); the rest read their file every time. PRODML's stock files
# state a pulse rate in float64, whose type the row cannot tell (a Python
# float where the file states its units), so a copy states none.
FROM_ROWS = {
    "febus_1.h5",
    "terra15_das_1_trimmed.hdf5",
    "opto_das_1.hdf5",
    "silixa_h5_1.hdf5",
    "ap_sensing_1.hdf5",
    "neubrex_das_1.h5",
    "optasense_odh4_1.h5",
    "nokia_ofdr_downsampled_1.h5",
    "prodml_fbe_1.h5",
    "edited_prodml_2.1.h5",
}
PRODML = "prodml_2.1.h5"
# Three members of each run, a file hard linked under each folder.
FOLDERS = ("one", "two", "three")


def _no_pulse_rate(h5):
    del h5["Acquisition"].attrs["PulseRate"]


def _gauge_in(units):
    """An edit stating the gauge length in `units`, or stating none."""

    def edit(h5):
        if units is None:
            del h5["Acquisition"].attrs["GaugeLength"]
        h5["Acquisition"].attrs["GaugeLength.uom"] = units or "m"

    return edit


@pytest.fixture
def runs(tmp_path):
    """Three members of each native format, a DASDAE one included."""
    made = tmp_path / "made"
    made.mkdir()
    edited(made, PRODML, _no_pulse_rate)
    dascore.write(dascore.get_example_patch(), made / "dasdae.h5", "DASDAE")
    sources = [fetch(n) for n in (*NATIVE_FILES, "prodml_fbe_1.h5")]
    sources += sorted(made.iterdir())
    for folder in FOLDERS:
        (tmp_path / folder).mkdir()
        for source in sources:
            (tmp_path / folder / source.name).hardlink_to(source)
    shutil.rmtree(made)
    return tmp_path


def _counted_rows(patches):
    """Each patch an iterator hands out, its source's fields, and how many
    files the engine decoded to make it.
    """
    out, it = [], iter(patches)
    while True:
        found = []
        decoded, _ = counted(lambda: found.append(next(it, None)))
        if found[0] is None:
            return out
        out.append((found[0], asdict(found[0]._source), decoded))


def _in_order(spool):
    """The members of each folder in turn, the run's in a known order."""
    return (p for f in FOLDERS for p in spool.select(source_path=f"*{f}/*"))


def _decodes(rows) -> dict[str, list[int]]:
    """The decodes of each file name's rows, in the order handed out."""
    out: dict[str, list[int]] = {}
    for patch, _, decoded in rows:
        out.setdefault(Path(patch._source.path).name, []).append(decoded)
    return out


def _expected(name: str, count: int, ids: bool) -> list[int]:
    """A file name's decodes: its run's first two rows, then none, where its
    rows are made from the index.
    """
    made = name in FROM_ROWS and ids
    return [1, 1] + [0 if made else 1] * (count - 2)


class TestRowsMade:
    """Members made from their index rows, equal to dascore's reads of them."""

    def _compare(self, spool, monkeypatch, check=True, ids=True, take=iter):
        """The members dascore's reads give and daso3's, compared, and each
        name's decodes checked where asked.
        """
        expected = _rows(spool, native=False, take=take)
        _natively(monkeypatch)
        actual = run(lambda: _counted_rows(take(spool)))
        assert expected.error is None and actual.error is None
        rows = [(p, source) for p, source, _ in actual.value]
        assert_same(expected, replace(actual, value=rows))
        decodes = _decodes(actual.value)
        if check:
            assert decodes == {
                name: _expected(name, len(counts), ids)
                for name, counts in decodes.items()
            }
        return decodes

    @pytest.mark.parametrize(
        "config", [{}, {"max_shift": 0.3}, {"patch_provenance": "disabled"}]
    )
    def test_iterated(self, runs, monkeypatch, config):
        """Every member handed out by iteration, its spool opened under a
        config still held or not.
        """
        with dascore.config_context(**config):
            spool = daso3.spool(runs).update(progress=None)
        kept = {k: v for k, v in config.items() if k != "max_shift"}
        with dascore.config_context(**kept):
            decodes = self._compare(spool, monkeypatch, ids=not kept)
        assert sum(map(len, decodes.values())) == 3 * 23

    def test_positions(self, runs, monkeypatch):
        """Every member handed out by position."""
        spool = daso3.spool(runs).update(progress=None)
        self._compare(spool, monkeypatch, take=lambda s: (s[i] for i in range(len(s))))

    @pytest.mark.parametrize(
        "query",
        [
            {"distance": (5, 100)},
            {"time": ("2016-03-08T17:40:35", "2023-04-26T16:30:00")},
        ],
        ids=["distance", "time"],
    )
    def test_trimmed(self, runs, monkeypatch, query):
        """Members a value range trims, cut as dascore's read cuts them."""
        spool = daso3.spool(runs).update(progress=None).select(**query)
        decodes = self._compare(spool, monkeypatch)
        assert sum(map(len, decodes.values())) > 10

    def test_rewritten_file(self, runs, monkeypatch):
        """A file rewritten under its row after its run was kept reads the
        file, as the stat check finds.
        """
        name = "terra15_das_1_trimmed.hdf5"
        spool = daso3.spool(runs).update(progress=None)
        for folder in FOLDERS[:2]:
            assert spool.select(source_path=f"*{folder}/{name}")[0] is not None
        path = runs / "three" / name
        path.unlink()
        shutil.copy(fetch(name), path)
        decodes = self._compare(
            spool.select(source_path=f"*three/{name}"), monkeypatch, check=False
        )
        assert decodes == {name: [1]}

    def test_one_member_twice(self, runs, monkeypatch):
        """A member read twice does not check its own template: another
        member's read does.
        """
        name = "terra15_das_1_trimmed.hdf5"
        spool = daso3.spool(runs).update(progress=None)

        def views(spool):
            for folder in ("one", "one", "two", "three"):
                yield from spool.select(source_path=f"*{folder}/{name}")

        decodes = self._compare(spool, monkeypatch, check=False, take=views)
        assert decodes == {name: [1, 1, 1, 0]}

    def test_row_without_offsets(self, runs, monkeypatch):
        """Rows their index states without the data's offsets, as an older
        index may, read the file.
        """
        daso3.spool(runs).update(progress=None)
        db = sqlite3.connect(runs / ".dascore_index.sqlite3")
        with db:
            db.execute("UPDATE patches SET data_offsets = NULL, data_chunk_rows = NULL")
        db.close()
        spool = daso3.spool(runs).select(source_path="*silixa*")
        decodes = self._compare(spool, monkeypatch, check=False)
        assert decodes == {"silixa_h5_1.hdf5": [1, 1, 1]}

    @pytest.mark.filterwarnings("ignore:Dropping gauge_length:UserWarning")
    @pytest.mark.parametrize(
        "units", [("bogus", None, "bogus"), (None,) * 3], ids=["warned", "unstated"]
    )
    def test_first_member_warned(self, tmp_path, monkeypatch, units):
        """A run whose first member's read warned reads every member from its
        file, the warning said each time; one stating no gauge length is made
        from its rows.
        """
        for folder, stated in zip(FOLDERS, units, strict=True):
            (tmp_path / folder).mkdir()
            made = edited(tmp_path, PRODML, _no_pulse_rate, _gauge_in(stated))
            made.rename(tmp_path / folder / made.name)
        spool = daso3.spool(tmp_path).update(progress=None)
        decodes = self._compare(spool, monkeypatch, check=False, take=_in_order)
        assert decodes == {f"edited_{PRODML}": [1, 1, int(units[0] == "bogus")]}


def _raw_moved(h5):
    h5.move("Acquisition/Raw[0]", "Acquisition/Raw[1]")


def _rate_unstated(h5):
    del h5["Acquisition"].attrs["PulseRate.uom"]


class TestRunsDiffer:
    """Members of one run whose files differ where their rows cannot say,
    read from their files.
    """

    def _run(self, tmp_path, monkeypatch, *edits):
        """A run of three members, the third's file edited, compared."""
        for folder, edit in zip(FOLDERS, ((), (), edits), strict=True):
            (tmp_path / folder).mkdir()
            made = edited(tmp_path, PRODML, _no_pulse_rate, *edit)
            made.rename(tmp_path / folder / made.name)
        spool = daso3.spool(tmp_path).update(progress=None)
        return TestRowsMade()._compare(spool, monkeypatch, check=False, take=_in_order)

    def test_another_key(self, tmp_path, monkeypatch):
        """A one-patch file keying its patch otherwise: the run's key hashed
        with its place does not give its row's ids.
        """
        decodes = self._run(tmp_path, monkeypatch, _raw_moved)
        assert decodes == {f"edited_{PRODML}": [1, 1, 1]}

    def test_float32_spacing(self, tmp_path):
        """A Febus zone spaced in float32 under a float64 origin (which
        dascore's reader reads), its grid stated by no float terms the row
        could rebuild it from.
        """

        def spacing(h5):
            zone = h5["fa1-21060063/Source1/Zone1"]
            zone.attrs["Spacing"] = zone.attrs["Spacing"].astype("float32")

        name = "febus_1.h5"
        for folder, edits in zip(FOLDERS, ((), (), (spacing,)), strict=True):
            (tmp_path / folder).mkdir()
            made = edited(tmp_path, name, *edits)
            made.rename(tmp_path / folder / made.name)
        spool = daso3.spool(tmp_path).update(progress=None)
        expected = _rows(spool, native=False, take=_in_order)
        actual = _rows(spool, native=True, take=_in_order)
        assert expected.error is None and len(expected.value) == 3
        assert_same(expected, actual)

    def test_converted_extra(self, tmp_path, monkeypatch):
        """A pulse rate in float64, a Python float where the file states its
        units and numpy's where not: the run reads its files.
        """
        unstated = (_rate_unstated,)
        for folder, edits in zip(FOLDERS, (unstated, unstated, ()), strict=True):
            (tmp_path / folder).mkdir()
            made = edited(tmp_path, PRODML, *edits)
            made.rename(tmp_path / folder / made.name)
        spool = daso3.spool(tmp_path).update(progress=None)
        decodes = TestRowsMade()._compare(
            spool, monkeypatch, check=False, take=_in_order
        )
        assert decodes == {f"edited_{PRODML}": [1, 1, 1]}


@pytest.mark.filterwarnings("ignore:Dropping gauge_length:UserWarning")
class TestDroppedValueSaidOnce:
    """A member made from its row does not say again the warning its file's
    read gives for a value it drops in units it cannot convert
    (docs/deviations.md).
    """

    @pytest.fixture
    def members(self, tmp_path):
        """A run's first two members stating no gauge length, then one
        stating it in units nothing converts: three views of one spool.
        """
        names = []
        for folder, units in zip(FOLDERS, (None, None, "bogus"), strict=True):
            (tmp_path / folder).mkdir()
            made = edited(tmp_path, PRODML, _no_pulse_rate, _gauge_in(units))
            names.append(made.rename(tmp_path / folder / made.name))
        spool = daso3.spool(tmp_path).update(progress=None)
        return [spool.select(source_path=f"*{n.parent.name}/*") for n in names]

    def test_said_by_the_read_not_the_row(self, members, monkeypatch):
        """The third member, made from its row, warns of nothing."""
        *kept, third = members
        expected = _rows(third, native=False)
        assert any("Dropping gauge_length" in m for _, m in expected.warnings)
        _natively(monkeypatch)
        assert run(lambda: [list(x) for x in kept]).warnings == ()
        made = run(lambda: _counted_rows(third))
        assert made.warnings == () and made.value[0][2] == 0
        rows = [(p, source) for p, source, _ in made.value]
        assert_same(replace(expected, warnings=()), replace(made, value=rows))


class TestRewrittenInPlace:
    """A file rewritten in place under its row, keeping its size and its
    mtime set back, hands out what its row states (docs/deviations.md).
    """

    def test_row_states_the_old_value(self, tmp_path):
        """The member states the old gauge length, the read the new one."""
        name = "terra15_das_1_trimmed.hdf5"
        for folder in FOLDERS:
            (tmp_path / folder).mkdir()
            made = edited(tmp_path, name)
            made.rename(tmp_path / folder / made.name)
        spool = daso3.spool(tmp_path).update(progress=None)
        first, second, third = (spool.select(source_path=f"*{f}/*") for f in FOLDERS)
        assert first[0] is not None and second[0] is not None
        path = Path(third[0]._source.path)
        stat = path.stat()
        with h5py.File(path, "a") as h5:
            h5.attrs.modify("gauge_length", 9.75)
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        assert path.stat().st_size == stat.st_size
        with daso3.native_readers(False):
            assert third[0].attrs.gauge_length == 9.75
        assert third[0].attrs.gauge_length == 2.45
