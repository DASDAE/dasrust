"""
The Rust API's directory spools (`crates/dasrust`) against
`dasrust.spool(directory).update()`, which the boundary suite keeps equal to
dascore's, through `_engine._rust_api`. Each keeps an index of its own in a
directory.

Directories of the registry files the Rust API reads, of MiniSEED files
under hive folders and of SAC files, each with a file no kernel reads:
members compare as `test_read` compares reads, and indexes table by table,
read with `sqlite3`, their row ids aside.
"""

import contextlib
import importlib.util
import os
import re
import shutil
import sqlite3
import time
from itertools import pairwise
from pathlib import Path

import dascore as dc
import numpy as np
import pytest
from dascore.exceptions import MissingPatchError, PatchError
from dascore.utils.downloader import fetch

import dasrust
from dasrust import _engine
from h5edits import edited, replace, set_attr
from parity import counted
from rust_api.test_patch import _assert_words

RUST = _engine._rust_api
INDEX = ".dasrust_index.sqlite3"
RUST_INDEX = ".dasrust_index_rust.sqlite3"
START = 1_700_000_000_000_000_000
SECOND = 1_000_000_000
# A file no native kernel reads, which neither library reads a patch of.
NOTES = "notes.txt"
# A file dasrust reads with dascore's reader, and the Rust API does not.
DASDAE = "example_dasdae_event_1.h5"


def _module(relative):
    """A test module of this suite, for what it writes or compares."""
    path = Path(__file__).parents[1] / relative
    spec = importlib.util.spec_from_file_location("rust_index_" + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


READ = _module("rust_api/test_read.py")
MERGE = _module("rust_api/test_merge.py")
MSEED = _module("io/test_mseed.py")
SAC = _module("io/test_sac.py")

# MiniSEED traces as (station, channel, minute): two stations, two
# channels, three minutes apart; every file a minute of 20 Hz samples.
TRACES = [(s, c, m) for s in ("ANMO", "SEP") for c in ("HHZ", "BHN") for m in (0, 2, 4)]


def _at(seconds):
    """The time `seconds` after the traces' first sample."""
    return np.datetime64(START + int(seconds * SECOND), "ns")


def _trace(path, station, channel, minute, seed=0):
    """A MiniSEED file of one trace."""
    sid = f"FDSN:XX_{station}_00_{'_'.join(channel)}"
    start = START + minute * 60 * SECOND
    raw = MSEED.trace(count=1200, sid=sid, start=start, rate=20.0, seed=seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return path


@pytest.fixture
def traces(tmp_path):
    """A directory of MiniSEED files, some under hive folders, and notes."""
    root = tmp_path / "traces"
    for k, (station, channel, minute) in enumerate(TRACES):
        folder = ["", "kind=raw/", "acquisition_key=XX.F1..A1/"][k % 3]
        name = f"{folder}XX.{station}.00.{channel}.{minute}.mseed"
        _trace(root / name, station, channel, minute, seed=k)
    (root / NOTES).write_text("not data")
    return root


@pytest.fixture
def sacs(tmp_path):
    """A directory of the SAC files `test_sac` writes, one of no samples."""
    root = tmp_path / "sacs"
    root.mkdir()
    for case, write in SAC.WRITTEN.items():
        write(root / f"{case}.sac")
    return root


@pytest.fixture
def registry(tmp_path):
    """A directory of every registry file the Rust API reads, and notes."""
    root = tmp_path / "registry"
    root.mkdir()
    for name in READ.NATIVE:
        shutil.copy2(fetch(name), root / name)
    (root / NOTES).write_text("not data")
    return root


def _python(root):
    """The spool dasrust gives of a directory, its index brought up to date."""
    return dasrust.spool(root).update(progress=None)


def _rust(root, *selects, members=True, again=False, update=False, index=None):
    """The Rust API's spool of a directory, its index `index`, or the one it
    keeps, its map in the folder dascore's config names, updated where
    `update`, put through `selects` in turn, each a dict of selectors: its
    members read, once more where `again`, or only counted.
    """
    maps = dc.get_config().directory_index_map_dir
    steps = [(dict(s), False) for s in selects]
    how = {"update": update, "index_path": index, "again": again}
    return RUST.open_spool(root, steps, members, maps, **how)


def _decoded(call):
    """How many files kernels decoded in a call, and what it gave."""
    out = []
    decoded, _ = counted(lambda: out.append(call()))
    return decoded, out[0]


def _members(spool, keep=lambda form: True):
    """A spool's members in order, each with its file's format, those of
    the formats `keep` keeps.
    """
    forms = spool.get_contents()["source_format"]
    return [(p, f) for p, f in zip(spool, forms, strict=True) if keep(f)]


def _same_members(rust, members):
    """The Rust spool's members are these, in order, each as `test_read`
    compares a read.
    """
    assert len(rust["members"]) == len(members)
    for made, (patch, form) in zip(rust["members"], members, strict=True):
        assert made["dims"] == patch.dims
        assert made["shape"] == patch.shape
        stated = READ._native(patch.data)
        assert np.dtype(made["dtype"]) == stated.dtype
        if made["data"] is None:
            assert stated.dtype.kind == "S"
        else:
            assert made["data"].tobytes() == stated.tobytes()
        READ._same_coords(made, patch, made["complete"])
        READ._same_attrs(made, patch, form, made["complete"])


def _rows(root, index=INDEX):
    """Each source's row and its patches' rows, by stored path."""
    sql = (
        "SELECT s.source_path, s.source_row, group_concat(p.patch_row) "
        "FROM sources s LEFT JOIN patches p ON p.source_row = s.source_row "
        "GROUP BY s.source_row"
    )
    with contextlib.closing(sqlite3.connect(root / index)) as conn:
        return {path: (row, patches) for path, row, patches in conn.execute(sql)}


def _snapshot(root, index=INDEX):
    """A directory's index as its rows state it, row ids aside: each
    source and its patches, each patch's attrs by name and its coordinates
    by their definitions; the attrs it knows, in the order its frame lists
    them, its metadata and its coordinate variants.
    """
    with contextlib.closing(sqlite3.connect(root / index)) as conn:
        query = conn.execute
        meta = query(
            "SELECT what_is_this, index_version, patch_count, snap, max_shift, "
            "max_time_span FROM meta_data"
        ).fetchall()
        known = query(
            "SELECT attr_name, value_kind, units FROM attr_meta ORDER BY rowid"
        ).fetchall()
        named = {
            c: (n, k)
            for n, k, c in query(
                "SELECT attr_name, value_kind, column_name FROM attr_meta"
            )
        }
        cursor = query("SELECT * FROM attrs")
        names = [c[0] for c in cursor.description][1:]
        attrs = {}
        for row in cursor:
            stated = zip(names, row[1:], strict=True)
            attrs[row[0]] = sorted((named[n], v) for n, v in stated if v is not None)
        runs = {}
        for row in query("SELECT * FROM coord_runs"):
            runs.setdefault(row[0], []).append(row[1:])
        defs = {
            r[0]: (r[1:], sorted(runs.get(r[0], [])))
            for r in query("SELECT * FROM coord_defs")
        }
        links = {}
        for row, name, dims, def_row, dtype in query("SELECT * FROM patch_coords"):
            links.setdefault(row, []).append((name, dims, dtype, defs[def_row]))
        cursor = query("SELECT * FROM patches")
        names = [c[0] for c in cursor.description]
        patches = {}
        for row in cursor:
            fields = dict(zip(names, row, strict=True))
            at, source = fields.pop("patch_row"), fields.pop("source_row")
            held = (
                sorted(fields.items()),
                attrs.get(at, []),
                sorted(links.get(at, [])),
            )
            patches.setdefault(source, []).append(held)
        cursor = query("SELECT * FROM sources")
        names = [c[0] for c in cursor.description]
        sources = []
        for row in cursor:
            fields = dict(zip(names, row, strict=True))
            source = fields.pop("source_row")
            sources.append((sorted(fields.items()), sorted(patches.get(source, []))))
        variants = sorted(query("SELECT * FROM coord_variants"))
    return meta, known, sorted(sources), variants


class TestMembers:
    """A directory's members are dasrust's, in its order."""

    def test_registry(self, registry):
        """Every registry file the Rust API reads; the notes skipped."""
        rust = _rust(registry)
        _same_members(rust, _members(_python(registry)))
        (path, why), *rest = rust["skipped"]
        assert not rest
        assert Path(path) == registry / NOTES
        assert "knows its format" in why

    def test_traces(self, traces):
        """MiniSEED files, their hive folders' attrs over their own: those
        under no hive folder complete.
        """
        rust = _rust(traces)
        _same_members(rust, _members(_python(traces)))
        attrs = [m["attrs"] for m in rust["members"]]
        stated = {(a.get("kind"), a["acquisition_key"]) for a in attrs}
        assert stated == {(None, ""), ("raw", ""), (None, "XX.F1..A1")}
        for made, a in zip(rust["members"], attrs, strict=True):
            assert made["complete"] == (
                a.get("kind") is None and not a["acquisition_key"]
            )

    def test_sacs(self, sacs):
        """SAC files, complete; one of no samples, which holds no patch."""
        rust = _rust(sacs)
        _same_members(rust, _members(_python(sacs)))
        assert all(m["complete"] for m in rust["members"])
        assert rust["skipped"] == [(str(sacs / "no_samples.sac"), "it holds no patch")]


# Selects of the traces, each a list of selector dicts applied in turn: hive
# attrs (miniSEED's codes are coordinates, which dascore's spools do not
# select by text) and time ranges cutting members, alone and chained.
TRACE_SELECTS = {
    "hive none": [{"kind": "done"}],
    "hive kind": [{"kind": "raw"}],
    "hive key glob": [{"acquisition_key": "XX.F1*"}],
    "time cut": [{"time": (_at(30), _at(150))}],
    "time open": [{"time": (None, _at(60))}],
    "glob then time": [{"kind": "r*"}, {"time": (_at(100), None)}],
    "time then glob": [{"time": (_at(130), _at(250))}, {"kind": "r?w"}],
    # a later range wider at one end: dasrust reads the last one's, then
    # states the hive pairs, then cuts to the first's, so the order of the
    # cuts names the member's data
    "time then wider": [
        {"time": (_at(130), _at(170))},
        {"time": (_at(100), _at(160))},
    ],
    "time then narrower": [
        {"time": (_at(100), _at(170))},
        {"time": (_at(130), _at(160))},
    ],
}


def _selected(spool, selects):
    for select in selects:
        spool = spool.select(**select)
    return spool


def _channels(names):
    """A MiniSEED file of a source of each channel, by its last letter: in
    version 2, or 3 where it is lower case, each of a length of its own.
    """
    return b"".join(
        MSEED.trace(
            sid=f"FDSN:XX_ANMO_00_H_H_{name.upper()}",
            count=100 * ord(name.upper()),
            version=3 if name.islower() else 2,
        )
        for name in names
    )


def _hived(root):
    """A directory, and the path of a file in a hive folder of it, whose
    patches are always read from it: `TestMadeFromRows` has the others.
    """
    path = root / "directory/kind=raw/a.mseed"
    path.parent.mkdir(parents=True)
    return root / "directory", path


# A file's channels as indexed and as rewritten since, and what each of its
# members, the indexed channels in order, is then.
REWRITTEN = {
    "another for its one": ("A", "C", ["missing"]),
    "another version": ("A", "a", ["missing"]),
    "an earlier version": ("a", "A", ["missing"]),
    "another beside its one": ("A", "AB", ["A"]),
    "one of several left": ("AB", "B", ["missing", "B"]),
    "another for several": ("AB", "C", ["missing", "missing"]),
    "another for one of several": ("AB", "CB", ["missing", "B"]),
    "several swapped": ("AB", "BA", ["A", "B"]),
}


# The stations of each of a directory's files: two sets, the second with a
# station more, so that the channels are numbered otherwise.
STATIONS = ["ACD", "ACD", "ABCD", "ACD", "ABCD", "ACD", "ABCD", "ACD"]


@pytest.fixture
def stations(tmp_path):
    """A directory of MiniSEED files of three channels of several stations."""
    root = tmp_path / "stations"
    root.mkdir()
    for k, names in enumerate(STATIONS):
        start = START + k * 60 * SECOND
        raw = (
            MSEED.trace(
                count=1200,
                sid=f"FDSN:XX_{s}_00_H_H_{c}",
                start=start,
                rate=20.0,
                seed=k,
            )
            for s in names
            for c in "ENZ"
        )
        (root / f"{k}.mseed").write_bytes(b"".join(raw))
    return root


class TestMadeFromRows:
    """A member made from its index row is the one its file's read gives."""

    @pytest.mark.parametrize("name", ["registry", "traces", "sacs", "days", "stations"])
    def test_as_read(self, request, name):
        """Every member, once the rows are known."""
        root = request.getfixturevalue(name)
        rust = _rust(root, again=True)
        python = [(p, f) for p, f in _members(_python(root)) if f != "DASDAE"]
        _same_members(rust, python)

    @pytest.mark.parametrize("by", ["iter", "merge"])
    def test_files_opened(self, stations, by):
        """One file for the labels of each set of stations, its own patches
        telling that the rows state them.
        """
        _rust(stations, members=False)
        maps = dc.get_config().directory_index_map_dir
        after = [("merge", "time")] if by == "merge" else None
        decoded, rust = _decoded(
            lambda: RUST.open_spool(stations, [], False, maps, after, "iter")
        )
        assert decoded == len(set(STATIONS))
        # a set's files join where no file of the other set is between them
        changes = sum(a != b for a, b in pairwise(STATIONS))
        assert rust["len"] == 3 * (len(STATIONS) if by == "iter" else changes + 1)

    def test_a_moved_directory(self, stations):
        """The ids of a file hash its path, so every patch has others where
        the directory is moved; it opens no more files for that.
        """
        _rust(stations, members=False)
        moved = stations.with_name("elsewhere")
        shutil.move(stations, moved)
        maps = dc.get_config().directory_index_map_dir
        decoded, rust = _decoded(
            lambda: RUST.open_spool(moved, [], False, maps, None, "iter")
        )
        assert decoded == len(set(STATIONS))
        for got, patch in zip(rust["answers"], _python(moved), strict=True):
            MERGE._assert_same(got, patch)

    def test_a_file_changed_since(self, stations):
        """Refused at the latest where its samples are used, until the spool
        is updated.
        """
        _rust(stations, members=False)
        os.utime(stations / "7.mseed", ns=(0, 0))
        with pytest.raises(dc.exceptions.PatchError, match=r"7\.mseed.*`update\(\)`"):
            _rust(stations)
        assert len(_rust(stations, update=True)["members"]) == 3 * len(STATIONS)


class TestSelect:
    """A directory spool's selects keep and cut the members dasrust's do."""

    @pytest.mark.parametrize("case", TRACE_SELECTS)
    def test_traces(self, traces, case):
        """MiniSEED traces by hive attrs and times."""
        selects = TRACE_SELECTS[case]
        rust = _rust(traces, *selects)
        python = _selected(_python(traces), selects)
        assert rust["len"] == len(python)
        _same_members(rust, _members(python))

    @pytest.mark.parametrize(
        "selects",
        [
            [{"distance": (10, 100)}],
            [{"time": (np.datetime64("2017-09-18"), np.datetime64("2023-01-01"))}],
            [{"distance": (None, 5)}, {"time": (np.datetime64("2020-01-01"), None)}],
        ],
        ids=["distance", "time", "distance then time"],
    )
    def test_registry(self, registry, selects):
        """The registry's files by distance and time, on the Rust API's
        rows, which dasrust's update then completes.
        """
        rust = _rust(registry, *selects)
        python = _selected(_python(registry), selects)
        assert rust["len"] == len(python)
        _same_members(rust, _members(python))

    @pytest.mark.parametrize("then", [None, (_at(130), _at(250))])
    def test_samples(self, traces, then):
        """Samples alone, which dasrust reads as the labels they pick, and
        samples then times, which it reads whole and cuts after the hive
        pairs.
        """
        maps = dc.get_config().directory_index_map_dir
        steps = [({"time": (5, -5)}, True)]
        python = _python(traces).select(time=(5, -5), samples=True)
        if then:
            steps.append(({"time": then}, False))
            python = python.select(time=then)
        rust = RUST.open_spool(traces, steps, True, maps)
        assert rust["len"] == len(python)
        _same_members(rust, _members(python))

    def test_a_member_a_selection_empties(self, days):
        """The stepless file holds no time in its gap, though its row spans
        it: the member at its position is dascore's `MissingPatchError`, as
        dasrust's is, and iteration and a load of every member skip it, as
        dasrust's iteration does, with no warning.
        """
        gap = {"time": (_at(40), _at(90))}
        maps = dc.get_config().directory_index_map_dir
        steps = [(gap, False)]
        each = RUST.open_spool(days, steps, False, maps, None, "each")
        python = _python(days).select(**gap)
        assert each["len"] == len(python)
        for k, got in enumerate(each["answers"]):
            if isinstance(got, MissingPatchError):
                with pytest.raises(MissingPatchError, match=re.escape(str(got))):
                    python[k]
            else:
                MERGE._assert_same(got, python[k])
        assert sum(isinstance(got, MissingPatchError) for got in each["answers"]) == 1
        with pytest.warns(UserWarning, match="Skipping patch"):
            iterated = list(python)
        assert len(iterated) == len(python) - 1
        for by in ("iter", "load_all"):
            rust = RUST.open_spool(days, steps, False, maps, None, by)["answers"]
            assert len(rust) == len(iterated)
            for got, patch in zip(rust, iterated, strict=True):
                MERGE._assert_same(got, patch)

    def test_a_member_its_file_no_longer_holds(self, tmp_path):
        """A file rewritten in its format since the index was updated, its
        first patch's key gone: dascore's member there is the emptied read's
        `MissingPatchError`, and its iteration skips it with a warning.
        dasrust's spool and the Rust API say that the file changed, and
        skip nothing.
        """

        def two(a, b, n=600):
            return MSEED.trace(sid=f"FDSN:XX_{a}_00_H_H_Z", count=n) + MSEED.trace(
                sid=f"FDSN:XX_{b}_00_B_H_N", count=900
            )

        root, path = _hived(tmp_path)
        path.write_bytes(two("AAA", "BBB"))
        (root / "z.mseed").write_bytes(two("CCC", "DDD"))
        _python(root)
        _rust(root, members=False)
        dc.spool(root).update(progress=None)
        path.write_bytes(two("EEE", "BBB", n=700))
        maps = dc.get_config().directory_index_map_dir
        each = RUST.open_spool(root, [], False, maps, None, "each")["answers"]
        gone = f"{path} no longer holds the MSEED 2 patch"
        assert isinstance(each[0], MissingPatchError)
        assert str(each[0]).startswith(gone)
        skipping = r"^Skipping patch at index 0 \(see #583\): No patch remained"
        spool = dc.spool(root)
        with pytest.raises(MissingPatchError, match=r"^No patch remained"):
            spool[0]
        with pytest.warns(UserWarning, match=skipping):
            assert len(list(spool)) == len(spool) - 1 == len(each) - 1
        spool = dasrust.spool(root)
        for read in (lambda: spool[0], lambda: list(spool)):
            with pytest.raises(PatchError, match=r"a\.mseed changed after"):
                read()
        for by in ("iter", "load_all"):
            with pytest.raises(MissingPatchError, match="no longer holds"):
                for got in RUST.open_spool(root, [], False, maps, None, by)["answers"]:
                    if isinstance(got, Exception):
                        raise got

    def test_a_member_whose_file_is_of_another_format(self, tmp_path):
        """A file replaced by one of another format since the index was
        updated is no missing member: dascore hands it to the recorded
        format's reader, which raises, and its iteration does not skip it,
        nor dasrust's. The Rust API declines it, naming both formats, and
        its iteration and load of every member give the error.
        """
        root, path = _hived(tmp_path)
        _trace(path, "ANMO", "HHZ", 0)
        _trace(root / "b.mseed", "ANMO", "BHN", 0)
        _python(root)
        _rust(root, members=False)
        dc.spool(root).update(progress=None)
        SAC.write(path)
        for library in (dc, dasrust):
            spool = library.spool(root)
            at = list(spool.get_contents()["source_path"]).index("kind=raw/a.mseed")
            for read in (lambda spool=spool, at=at: spool[at], lambda s=spool: list(s)):
                with pytest.raises(Exception, match="No miniSEED data") as raised:
                    read()
                assert not isinstance(raised.value, MissingPatchError)
        maps = dc.get_config().directory_index_map_dir
        each = RUST.open_spool(root, [], False, maps, None, "each")["answers"]
        refused = [p for p in each if isinstance(p, Exception)]
        assert len(each) == 2
        assert [type(e) for e in refused] == [ValueError]
        assert str(refused[0]) == (
            f"{path} was not read: it is SAC 6 now, where its index "
            "recorded MSEED 2; update the spool to index it again."
        )
        for by in ("iter", "load_all"):
            with pytest.raises(ValueError, match="it is SAC 6 now"):
                RUST.open_spool(root, [], False, maps, None, by)

    @pytest.mark.parametrize("case", REWRITTEN)
    def test_a_member_of_a_rewritten_file(self, tmp_path, case):
        """Each member of a file rewritten in its format since the index was
        updated is what dascore's spool makes of it: the patch its row's key
        names, its data id among its attrs; a missing patch where none is left,
        which dasrust's spool says of a file that changed.
        """
        before, after, outcomes = REWRITTEN[case]
        root, path = _hived(tmp_path)
        path.write_bytes(_channels(before))
        _python(root)
        _rust(root, members=False)
        dc.spool(root).update(progress=None)
        path.write_bytes(_channels(after))
        maps = dc.get_config().directory_index_map_dir
        rust = RUST.open_spool(root, [], False, maps, None, "each")["answers"]
        found = []
        for library in (dc, dasrust):
            spool = library.spool(root)
            assert len(rust) == len(spool)
            for k, got in enumerate(rust):
                try:
                    patch = spool[k]
                except Exception as error:
                    assert isinstance(got, MissingPatchError)
                    if library is dc:
                        assert isinstance(error, MissingPatchError)
                    else:
                        assert "`update()`" in str(error)
                    found.append("missing")
                    continue
                np.testing.assert_array_equal(got["data"], np.asarray(patch.data))
                assert got["attrs"]["data_id"] == patch.attrs.data_id
                found.append(patch.get_array("channel")[0][-1])
        assert found == outcomes * 2

    def test_counted_without_members(self, traces):
        """A select counts the rows it keeps, no member made."""
        asked = {"channel": "BHN"}
        decoded, rust = _decoded(lambda: _rust(traces, asked, members=False))
        assert (rust["len"], rust["members"]) == (len(TRACES) // 2, [])
        assert decoded == len(TRACES)


# MiniSEED days' starts in seconds, each file a minute of 20 Hz samples:
# the first two meet, a gap comes before the third, the fourth overlaps it,
# the fifth meets the fourth, and the last starts after a gap, half a step
# off their grid.
DAYS = [0, 60, 150, 205, 265, 400.025]
# H5Simple's file of times of no step, in a stretch before a gap and one
# after it, which a selection within the gap empties.
STEPLESS = "stepless.h5"


@pytest.fixture
def days(tmp_path):
    """A directory of two stations' MiniSEED days of two channels, each
    station's under a hive folder; a file of stepless times; a DASDAE file
    the Rust API skips; and notes.
    """
    root = tmp_path / "days"
    for station in ("ANMO", "SEP"):
        for channel in ("HHZ", "BHN"):
            for k, start in enumerate(DAYS):
                name = f"XX.{station}.00.{channel}.{k}.mseed"
                path = root / f"station={station}" / name
                sid = f"FDSN:XX_{station}_00_{'_'.join(channel)}"
                begin = START + int(start * SECOND)
                raw = MSEED.trace(count=1200, sid=sid, start=begin, rate=20.0, seed=k)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(raw)
    # starting with no other file
    begin = START / SECOND + 0.5
    times = begin + np.r_[np.arange(100) * 0.37, 100 + np.arange(100) * 0.41]
    data = replace("raw", np.ones((200, 3), "f4"))
    stepless = edited(tmp_path, "h5_simple_1.h5", data, replace("timestamp", times))
    shutil.move(stepless, root / STEPLESS)
    shutil.copy2(fetch(DASDAE), root / DASDAE)
    (root / NOTES).write_text("not data")
    return root


def _beyond(root, index):
    """Edit an index so one MiniSEED day's times hold more runs than it
    keeps, as a coordinate of more than `MAX_INDEX_RUNS` runs is stored:
    no kernel reads one.
    """
    sql = (
        "UPDATE coord_defs SET run_count = 300 WHERE coord_row IN ("
        "SELECT pc.coord_row FROM patch_coords pc "
        "JOIN patches p USING (patch_row) JOIN sources s USING (source_row) "
        "WHERE pc.coord_name = 'time' AND s.source_path = ?)"
    )
    with contextlib.closing(sqlite3.connect(root / index)) as conn, conn:
        changed = conn.execute(sql, ("station=ANMO/XX.ANMO.00.HHZ.3.mseed",)).rowcount
    assert changed == 1


def _ours(patch):
    """Whether an output is of the files the Rust API reads: all but the
    DASDAE file's, the one along distance.
    """
    return "distance" not in patch.dims


# A range of times across the gap before the third day and the fourth's
# overlap of it.
LATE = (_at(100), _at(250))
# Merges of a directory spool as (Rust steps, ops after them, the same of
# dasrust's spool).
MERGES = {
    "plain": ([], [("merge", "time")], lambda sp: sp.chunk(time=None)),
    "selected first": (
        [({"time": (_at(30), _at(300))}, False)],
        [("merge", "time")],
        lambda sp: sp.select(time=(_at(30), _at(300))).chunk(time=None),
    ),
    # the stepless file holds no time there, which planning opens it to see
    "selection in a gap": (
        [({"time": (_at(40), _at(90))}, False)],
        [("merge", "time")],
        lambda sp: sp.select(time=(_at(40), _at(90))).chunk(time=None),
    ),
    "attr first": (
        [({"station": "AN*"}, False)],
        [("merge", "time")],
        lambda sp: sp.select(station="AN*").chunk(time=None),
    ),
    "tolerance": (
        [],
        [("merge", "time", {"tolerance": 2000})],
        lambda sp: sp.chunk(time=None, tolerance=2000),
    ),
    "merged twice": (
        [],
        [("merge", "time"), ("merge", "time")],
        lambda sp: sp.chunk(time=None).chunk(time=None),
    ),
    # the first merge's members planned again, each read cut to its window
    "merged, selected, merged": (
        [],
        [("merge", "time"), ("select", {"time": LATE}), ("merge", "time")],
        lambda sp: sp.chunk(time=None).select(time=LATE).chunk(time=None),
    ),
}


# The merges whose selections of times cut the stepless file.
CUT = ("selected first", "selection in a gap", "merged, selected, merged")


class TestMerge:
    """A directory spool's merges make dasrust's outputs, and open the
    files dasrust's planning opens.
    """

    def _same(self, root, case):
        """The Rust API's merge of the directory is dasrust's, the DASDAE
        file's output aside: the files planning decodes, and the outputs, in
        the order of their first labels (docs/deviations.md,
        DASDAE/dasrust#96).
        """
        maps = dc.get_config().directory_index_map_dir
        steps, after, merged = MERGES[case]
        planned, _ = counted(lambda: RUST.open_spool(root, steps, False, maps, after))
        rust = RUST.open_spool(root, steps, False, maps, after, "iter")["answers"]
        assert planned == counted(lambda: len(merged(dasrust.spool(root))))[0]
        python = [p for p in merged(dasrust.spool(root)) if _ours(p)]
        python.sort(key=lambda patch: patch.get_coord("time").min())
        assert len(rust) == len(python)
        for got, patch in zip(rust, python, strict=True):
            MERGE._assert_same(got, patch)
        return planned

    @pytest.mark.parametrize("case", MERGES)
    def test_merges(self, days, case):
        """MiniSEED days with gaps and overlaps, the stepless file and the
        skipped DASDAE file among them.
        """
        _rust(days, members=False)
        _python(days)
        # planning opens the stepless file a selection of times cuts, and
        # no other
        assert self._same(days, case) == (case in CUT)

    @pytest.mark.parametrize("case", MERGES)
    def test_runs_beyond_the_index(self, days, case):
        """A row whose times hold more runs than its index keeps is opened
        to plan, as dasrust's planning opens it.
        """
        _rust(days, members=False)
        _python(days)
        before = self._same(days, case)
        for index in (INDEX, RUST_INDEX):
            _beyond(days, index)
        planned = self._same(days, case)
        # opened where the merge reaches it, and not within the gap
        assert (planned > before) == (case != "selection in a gap")

    def test_windows_of_a_file_share_its_scan(self, tmp_path):
        """Each file is scanned for the first window that reads it alone,
        and again once it changed, which an update of the index tells first.
        """
        root = tmp_path / "traces"
        paths = [
            _trace(root / f"{channel}.{minute}.mseed", "ANMO", channel, minute)
            for channel in ("BHN", "HHZ")
            for minute in (0, 2, 4)
        ]
        maps = dc.get_config().directory_index_map_dir
        after = [("merge", "time", {"length": 7.0, "keep_partial": True})]
        _rust(root, members=False)

        def windows():
            before = _engine.kernel_parses()
            made = RUST.open_spool(root, [], False, maps, after, "iter")["answers"]
            return made, _engine.kernel_parses() - before

        # one changed in the last three seconds is scanned for each window
        time.sleep(3.1)
        rust, scans = windows()
        assert scans == len(paths)
        python = list(dasrust.spool(root).chunk(time=7.0, keep_partial=True))
        assert len(rust) == len(python) == 9 * len(paths)
        for got, patch in zip(rust, python, strict=True):
            MERGE._assert_same(got, patch)
        assert windows()[1] == 0
        os.utime(paths[2], ns=(START, START))
        with pytest.raises(dc.exceptions.PatchError, match=r"4\.mseed.*`update\(\)`"):
            windows()
        _rust(root, members=False, update=True)
        time.sleep(3.1)
        again, scans = windows()
        assert (len(again), scans) == (len(rust), 1)


# The formats whose rows of complete attrs are dasrust's, table by table, for
# every registry file of the format and the edits below.
ALIKE = {"DASHDF5", "H5Simple", "MSEED", "SAC", "TDMS"}

# Registry files edited as dascore reads them otherwise than as stated: a
# coordinate's units in another spelling, and numbers of numpy's own types.
EDITED = {
    "units spelled": (
        "PoroTomo_iDAS_1.h5",
        lambda h5: h5["x"].attrs.__setitem__("units", "meters"),
    ),
    "float32 attr": ("h5_simple_1.h5", set_attr("/", "gain", np.float32(1.25))),
    "int16 attr": ("h5_simple_1.h5", set_attr("/", "taps", np.int16(7))),
}


def _alone(tmp_path, place):
    """The indexes the Rust API and dasrust make of one file alone in a
    directory: the file's format, whether the Rust API's row holds patches,
    all of complete attrs, and both snapshots.
    """
    root = tmp_path / "alone"
    root.mkdir()
    name = place(root)
    _rust(root, members=False)
    _python(root)
    with contextlib.closing(sqlite3.connect(root / RUST_INDEX)) as conn:
        whole = conn.execute("SELECT min(attrs_complete) FROM patches").fetchone()
    form = dasrust.get_format(root / name)[0]
    return form, whole == (1,), _snapshot(root, RUST_INDEX), _snapshot(root)


class TestRows:
    """A file's rows of complete attrs are those dasrust's update makes, of
    the formats alike.
    """

    def _check(self, form, whole, rust, python):
        if form in ALIKE and whole:
            assert rust == python

    @pytest.mark.parametrize("name", sorted(READ.NATIVE))
    def test_registry(self, tmp_path, name):
        """Each registry file the Rust API reads."""
        place = lambda root: shutil.copy2(fetch(name), root / name).name  # noqa: E731
        self._check(*_alone(tmp_path, place))

    @pytest.mark.parametrize("case", sorted(EDITED))
    def test_edited(self, tmp_path, case):
        """Registry files edited."""
        name, edit = EDITED[case]
        made = edited(tmp_path, name, edit)
        place = lambda root: shutil.copy2(made, root / name).name  # noqa: E731
        form, whole, rust, python = _alone(tmp_path, place)
        assert whole
        self._check(form, whole, rust, python)

    @pytest.mark.parametrize("case", sorted(SAC.WRITTEN))
    def test_sac(self, tmp_path, case):
        """The SAC files `test_sac` writes."""
        made = SAC.WRITTEN[case](tmp_path / f"{case}.sac")
        place = lambda root: shutil.copy2(made, root / made.name).name  # noqa: E731
        self._check(*_alone(tmp_path, place))

    def test_every_format_alike_is_seen(self, tmp_path):
        """Each format alike has a file here of complete attrs."""
        seen = set()
        for name in READ.NATIVE:
            root = tmp_path / name
            root.mkdir()
            place = lambda at, name=name: shutil.copy2(fetch(name), at / name).name  # noqa: E731
            form, whole, *_ = _alone(root, place)
            if whole:
                seen.add(form)
        assert seen | {"SAC"} >= ALIKE


def _hive_days(root, folder):
    """One station's MiniSEED days under `folder`, as `days` lays them."""
    for k, start in enumerate(DAYS):
        path = root / folder / f"XX.ANMO.00.HHZ.{k}.mseed"
        path.parent.mkdir(parents=True, exist_ok=True)
        begin = START + int(start * SECOND)
        sid = "FDSN:XX_ANMO_00_H_H_Z"
        raw = MSEED.trace(count=1200, sid=sid, start=begin, rate=20.0, seed=k)
        path.write_bytes(raw)
    return root


# Orders a walk meets two channels' files in, each by its channel and minute,
# with the channels of the merge's outputs then: one channel's files before
# the other's, either way, and a channel's run met first by its second file,
# the other channel's first file before its own first.
WALKS = {
    "A0 A1 A3 A4 B0 B1 B3 B4": "ABAB",
    "B4 B3 B1 B0 A4 A3 A1 A0": "BABA",
    "A1 B0 A0 B1 B4 A3 B3 A4": "ABBA",
    "B1 A0 B0 A1 A4 B3 A3 B4": "BAAB",
}


class TestMergeAgainstDascore:
    """A directory's merge against dascore's of the same directory, each
    library with its own index of it.
    """

    @pytest.mark.parametrize("folder", ["", "station=ANMO"])
    def test_a_stations_days(self, tmp_path, folder):
        """One station's days, two of them overlapping, in a flat folder
        and under a hive folder: the outputs name the data dascore's memory
        and directory spools of them name, as dasrust's directory spool
        does, their data dascore's.
        """
        root = _hive_days(tmp_path / "days", folder)
        maps = dc.get_config().directory_index_map_dir
        after = [("merge", "time")]
        rust = RUST.open_spool(root, [], False, maps, after, "iter")["answers"]
        ids = {
            "rust": [p["attrs"]["data_id"] for p in rust],
            "dasrust": [p.attrs.data_id for p in _python(root).chunk(time=None)],
        }
        directory = dc.spool(root).update(progress=None)
        memory = dc.spool(list(directory))
        ids["dascore memory"] = [p.attrs.data_id for p in memory.chunk(time=None)]
        ids["dascore"] = [p.attrs.data_id for p in directory.chunk(time=None)]
        assert ids["rust"] == ids["dasrust"] == ids["dascore memory"] == ids["dascore"]
        merged = list(directory.chunk(time=None))
        assert len(rust) == len(merged)
        for got, patch in zip(rust, merged, strict=True):
            np.testing.assert_array_equal(got["data"], np.asarray(patch.data))
        # the overlap's output, a member of it cut
        assert (1, 3500) in [p["data"].shape for p in rust]

    @pytest.mark.parametrize("walk", WALKS)
    def test_outputs_that_start_together(self, tmp_path, walk):
        """Two channels' runs of two minutes, then two more after a gap, an
        output of each channel starting with one of the other's: those come
        in the order the walk met them, each by the first met of its files,
        as dascore's do.
        """
        root = tmp_path / "met"
        root.mkdir()
        met = walk.split()
        for k in range(len(met)):
            (root / f"{k}.mseed").touch()
        # a walk takes a directory as it is listed, which file systems do in
        # orders of their own, so each file is written where it is met
        for path, (channel, minute) in zip(list(os.scandir(root)), met, strict=True):
            _trace(Path(path), "ANMO", f"HH{channel}", int(minute))
        maps = dc.get_config().directory_index_map_dir
        after = [("merge", "time")]
        rust = RUST.open_spool(root, [], False, maps, after, "iter")["answers"]
        dascore = dc.spool(root).update(progress=None).chunk(time=None)
        codes = {
            "rust": [p["coords"]["channel"]["values"][0] for p in rust],
            "dasrust": [
                p.get_array("channel")[0] for p in _python(root).chunk(time=None)
            ],
            "dascore": [p.get_array("channel")[0] for p in dascore],
        }
        wanted = [f"HH{channel}" for channel in WALKS[walk]]
        assert codes == {library: wanted for library in codes}


class TestTwoIndexes:
    """Each library keeps an index of its own, and neither opens the
    other's.
    """

    def test_each_scans_for_itself(self, registry):
        """The files each made are those it makes alone, whichever is first,
        and the other's is left as it is.
        """
        shutil.copy2(fetch(DASDAE), registry / DASDAE)
        rust = _rust(registry, members=False)
        ours = _stat(registry / RUST_INDEX)
        assert not (registry / INDEX).exists()
        python = _python(registry)
        assert (len(python), _stat(registry / RUST_INDEX)) == (rust["len"] + 1, ours)
        theirs = _stat(registry / INDEX)
        again = _rust(registry, members=False, update=True)
        assert (again["scanned"], again["len"]) == (0, rust["len"])
        assert _stat(registry / INDEX) == theirs
        first = _snapshot(registry), _snapshot(registry, RUST_INDEX)
        # Windows removes no file that is open
        del python
        for index in (INDEX, RUST_INDEX):
            (registry / index).unlink()
        _python(registry)
        _rust(registry, members=False)
        assert first == (_snapshot(registry), _snapshot(registry, RUST_INDEX))

    def test_one_file_given_to_both(self, traces, tmp_path):
        """A file one library was given is not read by the other as its own:
        the Rust API refuses dasrust's, left as it is, and dasrust builds
        the Rust API's again, with a warning.
        """
        index = tmp_path / "index.sqlite3"
        dasrust.spool(traces, index=index).update(progress=None)
        stat = _stat(index)
        with pytest.raises(Exception, match="scanned by dasrust's readers"):
            _rust(traces, members=False, index=index)
        assert _stat(index) == stat
        index = tmp_path / "rust.sqlite3"
        _rust(traces, members=False, index=index)
        with pytest.warns(UserWarning, match="by the Rust API's readers; rescanning"):
            assert len(dasrust.spool(traces, index=index)) == len(TRACES)


def _meta(root, *columns, index=INDEX):
    with contextlib.closing(sqlite3.connect(root / index)) as conn:
        sql = f"SELECT {', '.join(columns)} FROM meta_data"
        return conn.execute(sql).fetchone()


# The directory dasrust 0.0.1 indexed (`tests/data/index_0_0_1.py`): its
# index of version 3, a file its kernel declined among its files.
RELEASED = Path(__file__).parents[1] / "data" / "index_0_0_1"


def _released(tmp_path):
    """A copy of the directory dasrust 0.0.1 indexed, its files stamped
    with the times its index stores, and the index with the times the
    filesystem keeps of them: Windows counts in 100 nanoseconds.
    """
    root = tmp_path / "released"
    shutil.copytree(RELEASED, root)
    with contextlib.closing(sqlite3.connect(root / INDEX)) as conn:
        stored = conn.execute("SELECT source_path, mtime_ns FROM sources").fetchall()
        for path, mtime in stored:
            os.utime(root / path, ns=(mtime, mtime))
            kept = (root / path).stat().st_mtime_ns
            if kept != mtime:
                sql = "UPDATE sources SET mtime_ns = ? WHERE source_path = ?"
                conn.execute(sql, (kept, path))
        conn.commit()
    return root


# How each library opens a directory, and the index it keeps there.
USES = {
    "rust": (lambda root: _rust(root, members=False), RUST_INDEX),
    "python": (lambda root: len(dasrust.spool(root)), INDEX),
}


# The version of the index both write.
VERSION = 10


class TestSchema:
    """An index of an older version is built again; a newer one is refused."""

    def test_version(self, traces):
        """The version the Rust API writes."""
        _rust(traces, members=False)
        meta = _meta(traces, "what_is_this", "index_version", index=RUST_INDEX)
        assert meta == ("dasrust_spool_index", VERSION)

    @pytest.mark.parametrize("library", USES)
    def test_an_older_index_is_rebuilt(self, traces, library):
        """By the library that made it."""
        use, index = USES[library]
        use(traces)
        with contextlib.closing(sqlite3.connect(traces / index)) as conn:
            conn.execute("UPDATE meta_data SET index_version = index_version - 1")
            conn.commit()
        assert _decoded(lambda: use(traces))[0] == len(TRACES)
        assert _meta(traces, "index_version", index=index) == (VERSION,)
        assert _decoded(lambda: use(traces))[0] == 0

    @pytest.mark.parametrize("library", USES)
    def test_a_newer_index_is_refused(self, traces, library):
        """By each library, the index left as it is."""
        use, index = USES[library]
        use(traces)
        with contextlib.closing(sqlite3.connect(traces / index)) as conn:
            conn.execute("UPDATE meta_data SET index_version = index_version + 1")
            conn.commit()
        with pytest.raises(Exception, match="written by a newer dasrust"):
            use(traces)
        assert _meta(traces, "index_version", index=index) == (VERSION + 1,)

    def test_the_index_dasrust_0_0_1_wrote(self, tmp_path):
        """The index dasrust 0.0.1 wrote, of a file its kernel declined among
        others, is built again by dasrust's first use, and read as it stands
        after; the Rust API leaves it and builds its own.
        """
        root = _released(tmp_path)
        before = (root / INDEX).read_bytes()
        rust = _rust(root, members=False)
        assert (rust["scanned"], (root / INDEX).read_bytes()) == (3, before)
        use, _ = USES["python"]
        assert _decoded(lambda: use(root))[0] == 3
        assert _meta(root, "index_version") == (VERSION,)
        # the last file's text and numbers, one patch then, are two
        assert (len(_python(root)), rust["len"], rust["skipped"]) == (4, 4, [])
        for use, _ in USES.values():
            assert _decoded(lambda use=use: use(root))[0] == 0

    def test_a_read_only_archive_dasrust_0_0_1_indexed(self, tmp_path):
        """The same, an archive that cannot be written: its index is as none,
        and left as it is, and each library keeps its own in the cache, or
        where told to keep it.
        """
        root = _released(tmp_path)
        before = (root / INDEX).read_bytes()
        paths = [root, *root.rglob("*")]

        def allow(write):
            for path in paths:
                folder = path.is_dir()
                path.chmod((0o755 if folder else 0o644) & (0o777 if write else 0o555))

        def scanned(**where):
            return _rust(root, members=False, **where)["scanned"]

        allow(False)
        try:
            if os.access(root, os.W_OK):
                pytest.skip("the filesystem lets a read-only directory be written")
            assert [scanned(), scanned()] == [3, 0]
            assert len(dasrust.spool(root).update(progress=None)) == 4
            maps = dc.get_config().directory_index_map_dir
            assert dasrust.spool(root).indexer.index_path.parent == maps / ".dasrust"
            elsewhere = tmp_path / "index.sqlite3"
            assert [scanned(index=elsewhere), scanned()] == [3, 0]
            theirs = tmp_path / "python.sqlite3"
            assert len(dasrust.spool(root, index=theirs)) == 4
            assert dasrust.spool(root).indexer.index_path == theirs
            assert (root / INDEX).read_bytes() == before
        finally:
            allow(True)


def _changed(traces):
    """A file added under `traces`, one rewritten and one removed."""
    _trace(traces / "XX.NEW.00.HHZ.0.mseed", "NEW", "HHZ", 1)
    _trace(traces / "XX.ANMO.00.HHZ.0.mseed", "ANMO", "HHZ", 0, seed=99)
    (traces / "XX.SEP.00.BHN.0.mseed").unlink()


def _stat(path):
    """A file's modification time and size."""
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size


class TestOpen:
    """An open reads the index as it stands, as dascore's `spool(dir)`
    does, and builds it only where there is none.
    """

    def test_no_index_is_built(self, traces):
        """With no index, an open builds one, every file scanned."""
        assert not (traces / RUST_INDEX).exists()
        opened = _rust(traces, members=False)
        assert (opened["scanned"], opened["len"]) == (len(TRACES) + 1, len(TRACES))
        assert (traces / RUST_INDEX).exists()

    def test_an_index_is_read_as_it_stands(self, traces):
        """A directory changed since its index was made: the open scans and
        writes nothing, and its rows are those dasrust's spool of one made
        then lists before an update.
        """
        _rust(traces, members=False)
        _python(traces)
        _changed(traces)
        stat = _stat(traces / RUST_INDEX)
        decoded, opened = _decoded(lambda: _rust(traces, members=False))
        assert (decoded, opened["scanned"], opened["len"]) == (0, 0, len(TRACES))
        assert _stat(traces / RUST_INDEX) == stat
        assert opened["len"] == len(dasrust.spool(traces))
        # members of the files unchanged read as dasrust's
        kept = {"kind": "raw"}
        rows = _python(traces).select(**kept)
        _same_members(_rust(traces, kept, update=True), _members(rows))

    def test_an_index_whose_first_update_never_finished_is_built(self, traces):
        """An index whose first update was cut short, its last batch not
        written, is finished: the files it did not reach are scanned, as
        dasrust's spool scans them when its rows are first read.
        """
        _rust(traces, members=False)
        with contextlib.closing(sqlite3.connect(traces / RUST_INDEX)) as conn, conn:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("DELETE FROM sources WHERE source_path LIKE 'kind=raw/%'")
            conn.execute("UPDATE meta_data SET last_indexed_ns = 0")
        opened = _rust(traces, members=False)
        cut = len(list((traces / "kind=raw").iterdir()))
        assert (opened["scanned"], opened["len"]) == (cut, len(TRACES))
        assert _meta(traces, "last_indexed_ns", index=RUST_INDEX)[0] > 0

    def test_a_read_only_archive(self, traces):
        """An archive its index sits in that cannot be written, its files
        changed since: the open lists and loads as the index stands, and an
        update is refused as dasrust's is, naming the index.
        """
        _python(traces)
        _rust(traces, members=False)
        _trace(traces / "XX.NEW.00.HHZ.0.mseed", "NEW", "HHZ", 1)
        os.utime(traces / "kind=raw/XX.ANMO.00.HHZ.2.mseed", ns=(0, 0))
        paths = [traces, *traces.rglob("*")]
        for path in paths:
            path.chmod(0o555 if path.is_dir() else 0o444)
        try:
            if os.access(traces, os.W_OK):
                pytest.skip("the filesystem lets a read-only directory be written")
            stat = _stat(traces / RUST_INDEX)
            rust = _rust(traces)
            assert (rust["scanned"], rust["len"]) == (0, len(TRACES))
            _same_members(rust, _members(dasrust.spool(traces)))
            assert _stat(traces / RUST_INDEX) == stat
            updates = {
                INDEX: lambda: _python(traces),
                RUST_INDEX: lambda: _rust(traces, members=False, update=True),
            }
            for index, update in updates.items():
                refused = f"Cannot write the index {traces / index}: attempt to write a"
                refused = f"^{re.escape(refused)} readonly database$"
                with pytest.raises(dc.exceptions.InvalidIndexError, match=refused):
                    update()
        finally:
            for path in paths:
                path.chmod(0o755 if path.is_dir() else 0o644)

    def test_a_read_only_archive_unchanged(self, traces):
        """Its update, no file changed, writes nothing and succeeds; each
        library with no index there keeps one in the map.
        """
        _rust(traces, members=False)
        paths = [traces, *traces.rglob("*")]
        for path in paths:
            path.chmod(0o555 if path.is_dir() else 0o444)
        try:
            if os.access(traces, os.W_OK):
                pytest.skip("the filesystem lets a read-only directory be written")
            stat = _stat(traces / RUST_INDEX)
            assert _rust(traces, members=False, update=True)["scanned"] == 0
            assert _stat(traces / RUST_INDEX) == stat
            assert len(_python(traces)) == len(TRACES)
            assert not (traces / INDEX).exists()
        finally:
            for path in paths:
                path.chmod(0o755 if path.is_dir() else 0o644)


class TestUpdate:
    """`update` scans only what changed."""

    def test_unchanged(self, traces):
        """An unchanged directory is walked, and no file read."""
        first = _rust(traces, members=False)
        assert first["scanned"] == len(TRACES) + 1
        decoded, again = _decoded(lambda: _rust(traces, members=False, update=True))
        assert (decoded, again["scanned"]) == (0, 0)
        assert again["skipped"] == first["skipped"]

    def test_changed(self, traces):
        """A file added, one rewritten and one removed: those two scanned,
        and the members dasrust's after its own update.
        """
        _rust(traces, members=False)
        _changed(traces)
        opening = lambda: _rust(traces, members=False, update=True)  # noqa: E731
        decoded, opened = _decoded(opening)
        assert (decoded, opened["scanned"], opened["len"]) == (2, 2, len(TRACES))
        _same_members(_rust(traces), _members(_python(traces)))

    def test_moved(self, traces):
        """A file moved under a hive folder is renamed in place, unread, its
        folder's attrs then its own.
        """
        _rust(traces, members=False)
        moved = traces / "kind=moved" / "XX.ANMO.00.HHZ.0.mseed"
        moved.parent.mkdir()
        (traces / "XX.ANMO.00.HHZ.0.mseed").rename(moved)
        opening = lambda: _rust(traces, members=False, update=True)  # noqa: E731
        decoded, opened = _decoded(opening)
        assert (decoded, opened["scanned"]) == (0, 0)
        _same_members(_rust(traces), _members(_python(traces)))

    def test_only_a_root_spool_updates(self, tmp_path):
        """A spool selected or merged is refused, as dasrust's selected
        spool is; one of patches given is current as it is.
        """
        root = tmp_path / "station"
        for minute in range(3):
            _trace(root / f"XX.ANMO.00.HHZ.{minute}.mseed", "ANMO", "HHZ", minute)
        maps = dc.get_config().directory_index_map_dir
        selected = [({"time": (_at(0), None)}, False)]
        with pytest.raises(dc.exceptions.InvalidSpoolError) as python:
            dasrust.spool(root).select(time=(_at(0), None)).update()
        for steps, after in [(selected, []), ([], [("merge", "time")])]:
            after = [*after, ("update",)]
            with pytest.raises(dc.exceptions.InvalidSpoolError) as rust:
                RUST.open_spool(root, steps, False, maps, after)
            _assert_words(rust.value, python.value)
        patches = list(_python(root))
        updated = RUST.spool(patches, [], after=[("update",)])[1]
        assert len(updated) == len(patches)
        for got, patch in zip(updated, patches, strict=True):
            MERGE._assert_same(got, patch)


class TestSkipped:
    """What the walk cannot read is skipped, with why."""

    def test_unreadable_folder(self, traces):
        """A folder the walk may not list, as dasrust warns of it."""
        locked = traces / "locked"
        locked.mkdir()
        locked.chmod(0)
        try:
            if os.access(locked, os.R_OK):
                pytest.skip("the filesystem lets an unreadable folder be read")
            rust = _rust(traces, members=False)
        finally:
            locked.chmod(0o755)
        assert (str(locked), "Permission denied") in rust["skipped"]

    def test_asked_again(self, traces):
        """A file an earlier open scanned is asked again why it gave none."""
        first = _rust(traces, members=False)["skipped"]
        assert _rust(traces, members=False)["skipped"] == first


class TestLocations:
    """The Rust API keeps an index as dasrust does: in the directory, where
    it was given one, or in the map.
    """

    def test_an_unwritable_directory_is_indexed_in_the_map(self, traces, tmp_path):
        """Each library's is a file of its own folder there."""
        maps = tmp_path / "maps"
        traces.chmod(0o555)
        try:
            if os.access(traces, os.W_OK):
                pytest.skip("the filesystem lets a read-only directory be written")
            with dc.config_context(directory_index_map_dir=maps):
                for scanned in (len(TRACES) + 1, 0):
                    rust = _rust(traces, members=False)
                    assert (rust["scanned"], rust["len"]) == (scanned, len(TRACES))
                spool = _python(traces)
                assert len(spool) == len(TRACES)
                held = {p.parent.name for p in maps.rglob(".dasrust_index_*.sqlite3")}
                assert held == {".dasrust", ".dasrust_rust"}
                assert spool.indexer.index_path.parent == maps / ".dasrust"
            assert not (traces / INDEX).exists()
            assert not (traces / RUST_INDEX).exists()
        finally:
            traces.chmod(0o755)

    def test_an_index_given_is_mapped(self, traces, tmp_path):
        """One the Rust API was given is the one its next open finds, and
        not dasrust's.
        """
        index = tmp_path / "elsewhere.sqlite3"
        with dc.config_context(directory_index_map_dir=tmp_path / "maps"):
            _rust(traces, members=False, index=index)
            decoded, rust = _decoded(lambda: _rust(traces, members=False))
            assert (decoded, rust["scanned"], rust["len"]) == (0, 0, len(TRACES))
            assert not (traces / RUST_INDEX).exists()
            assert dasrust.spool(traces).indexer.index_path == traces / INDEX


class TestDeviations:
    """Where the Rust API's directory spools differ from dascore's."""

    def test_a_directory_format_is_walked(self, tmp_path):
        """A Zarr store is one source to dascore, which reads it. The Rust
        API walks into it, and skips each file it holds.
        """
        dc.write(dc.get_example_patch(), tmp_path / "store.zarr", "ZARR")
        rust = _rust(tmp_path, members=False)
        assert rust["len"] == 0
        skipped = {Path(p).relative_to(tmp_path).parts[0] for p, _ in rust["skipped"]}
        assert skipped == {"store.zarr"}
        assert len(rust["skipped"]) > 1
        assert len(_python(tmp_path)) == 1

    def test_files_only_dascore_reads_are_skipped(self, tmp_path):
        """A DASDAE file, which dascore reads, holds no member here."""
        shutil.copy2(fetch(DASDAE), tmp_path / "event.h5")
        rust = _rust(tmp_path, members=False)
        assert rust["len"] == 0
        assert "DASDAE" in rust["skipped"][0][1]
        assert len(_python(tmp_path)) == 1

    def test_raw_attrs_select_as_read(self, registry):
        """A select of the Rust API reads the attrs of a format whose read
        gives them raw as read, where dasrust's reads them validated.
        """
        gauge = {"gauge_length": (0, 20)}
        rust = _rust(registry, gauge, members=False)["len"]
        assert rust < len(_python(registry).select(**gauge))
