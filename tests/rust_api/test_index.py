"""
The Rust API's directory spools (`crates/dasrust`) against
`dasrust.spool(directory).update()`, which the boundary suite keeps equal to
dascore's, through `_engine._rust_api`. Both keep one index of a directory,
in the same file: the Rust API's scans leave the sources whose attrs they
leave raw, or that no native kernel reads, provisional, which dasrust's
queries do not show until its update reads them again.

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
import sys
import warnings
from pathlib import Path

import dascore as dc
import numpy as np
import pandas as pd
import pytest
from dascore.exceptions import InvalidSpoolQueryError, MissingPatchError
from dascore.utils.downloader import fetch

import dasrust
from dasrust import _engine
from h5edits import edited, replace, set_attr
from parity import counted

RUST = _engine._rust_api
INDEX = ".dasrust_index.sqlite3"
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


def _rust(root, *selects, members=True, update=False):
    """The Rust API's spool of a directory, its index where dascore's
    config puts dasrust's, updated where `update`, put through `selects` in
    turn, each a dict of selectors: its members read, or only counted.
    """
    maps = dc.get_config().directory_index_map_dir
    steps = [(dict(s), False) for s in selects]
    return RUST.open_spool(root, steps, members, maps, update=update)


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


def _sources(root):
    """Each source of a directory's index, by stored path: whether it is
    provisional, and whether it holds a patch of raw attrs, or none.
    """
    sql = (
        "SELECT s.source_path, s.provisional, "
        "count(p.patch_row) = 0 OR max(p.attrs_complete = 0) "
        "FROM sources s LEFT JOIN patches p ON p.source_row = s.source_row "
        "GROUP BY s.source_row"
    )
    with contextlib.closing(sqlite3.connect(root / INDEX)) as conn:
        rows = conn.execute(sql).fetchall()
    return {path: (bool(mark), bool(left)) for path, mark, left in rows}


def _rows(root):
    """Each source's row and its patches' rows, by stored path."""
    sql = (
        "SELECT s.source_path, s.source_row, group_concat(p.patch_row) "
        "FROM sources s LEFT JOIN patches p ON p.source_row = s.source_row "
        "GROUP BY s.source_row"
    )
    with contextlib.closing(sqlite3.connect(root / INDEX)) as conn:
        return {path: (row, patches) for path, row, patches in conn.execute(sql)}


def _provisional(root):
    return {path for path, (mark, _) in _sources(root).items() if mark}


def _snapshot(root):
    """A directory's index as its rows state it, row ids aside: each
    source and its patches, each patch's attrs by name and its coordinates
    by their definitions; the attrs it knows, in the order its frame lists
    them, its metadata and its coordinate variants.
    """
    with contextlib.closing(sqlite3.connect(root / INDEX)) as conn:
        query = conn.execute
        meta = query(
            "SELECT what_is_this, index_version, patch_count, snap, max_shift, "
            "max_time_span FROM meta_data"
        ).fetchall()
        known = query(
            "SELECT attr_name, value_kind, units, provisional IS 1 FROM attr_meta "
            "ORDER BY rowid"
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
        assert "undecided" in why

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


# Selects of the traces, each a list of selector dicts applied in turn: tag
# globs and labels (miniSEED's codes are coordinates, which a spool selects
# by range only, so its NSLC is the tag), hive attrs, and time ranges
# cutting members, alone and chained.
TRACE_SELECTS = {
    "tag glob": [{"tag": "XX.ANMO.00.HH*"}],
    "tag label": [{"tag": "XX.SEP.00.BHN"}],
    "tag none": [{"tag": "YY.*"}],
    "hive kind": [{"kind": "raw"}],
    "hive key glob": [{"acquisition_key": "XX.F1*"}],
    "time cut": [{"time": (_at(30), _at(150))}],
    "time open": [{"time": (None, _at(60))}],
    "glob then time": [{"tag": "*HHZ"}, {"time": (_at(100), None)}],
    "time then glob": [{"time": (_at(130), _at(250))}, {"tag": "XX.SEP*"}],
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


# A file's channels as indexed and as rewritten since, and what each of its
# members, the indexed channels in order, is then.
REWRITTEN = {
    "another for its one": ("A", "C", ["C"]),
    "another version": ("A", "a", ["A"]),
    "an earlier version": ("a", "A", ["A"]),
    "several for its one": ("A", "AB", ["error"]),
    "one of several left": ("AB", "B", ["missing", "B"]),
    "another for several": ("AB", "C", ["missing", "missing"]),
    "another for one of several": ("AB", "CB", ["missing", "B"]),
    "several swapped": ("AB", "BA", ["A", "B"]),
}


class TestSelect:
    """A directory spool's selects keep and cut the members dasrust's do."""

    @pytest.mark.parametrize("case", TRACE_SELECTS)
    def test_traces(self, traces, case):
        """MiniSEED traces by their tags, hive attrs and times."""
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
        `MissingPatchError`, as dasrust's is, and their iteration skips it
        with a warning. The Rust API's names the file and the patch, and its
        iteration and load of every member skip it, with no warning.
        """

        def two(a, b, n=600):
            return MSEED.trace(sid=f"FDSN:XX_{a}_00_H_H_Z", count=n) + MSEED.trace(
                sid=f"FDSN:XX_{b}_00_B_H_N", count=900
            )

        root = tmp_path / "rewritten"
        root.mkdir()
        (root / "a.mseed").write_bytes(two("AAA", "BBB"))
        (root / "b.mseed").write_bytes(two("CCC", "DDD"))
        _python(root)
        dc.spool(root).update(progress=None)
        (root / "a.mseed").write_bytes(two("EEE", "FFF", n=700))
        maps = dc.get_config().directory_index_map_dir
        each = RUST.open_spool(root, [], False, maps, None, "each")["answers"]
        gone = f"{root / 'a.mseed'} no longer holds the MSEED 2 patch"
        assert isinstance(each[0], MissingPatchError)
        assert str(each[0]).startswith(gone)
        skipping = r"^Skipping patch at index 0 \(see #583\): No patch remained"
        for library in (dc, dasrust):
            spool = library.spool(root)
            with pytest.raises(MissingPatchError, match=r"^No patch remained"):
                spool[0]
            with pytest.warns(UserWarning, match=skipping):
                iterated = list(spool)
            assert len(iterated) == len(spool) - 1 == len(each) - 1
        for by in ("iter", "load_all"):
            rust = RUST.open_spool(root, [], False, maps, None, by)["answers"]
            assert len(rust) == len(iterated)
            for got, patch in zip(rust, iterated, strict=True):
                MERGE._assert_same(got, patch)

    def test_a_member_whose_file_is_of_another_format(self, tmp_path):
        """A file replaced by one of another format since the index was
        updated is no missing member: dascore hands it to the recorded
        format's reader, which raises, and its iteration does not skip it,
        nor dasrust's. The Rust API declines it, naming both formats, and
        its iteration and load of every member give the error.
        """
        root = tmp_path / "replaced"
        root.mkdir()
        _trace(root / "a.mseed", "ANMO", "HHZ", 0)
        _trace(root / "b.mseed", "ANMO", "BHN", 0)
        _python(root)
        dc.spool(root).update(progress=None)
        SAC.write(root / "a.mseed")
        for library in (dc, dasrust):
            spool = library.spool(root)
            at = list(spool.get_contents()["source_path"]).index("a.mseed")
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
            f"{root / 'a.mseed'} was not read: it is SAC 6 now, where its index "
            "recorded MSEED 2; update the spool to index it again."
        )
        for by in ("iter", "load_all"):
            with pytest.raises(ValueError, match="it is SAC 6 now"):
                RUST.open_spool(root, [], False, maps, None, by)

    @pytest.mark.parametrize("case", REWRITTEN)
    def test_a_member_of_a_rewritten_file(self, tmp_path, case):
        """Each member of a file rewritten in its format since the index was
        updated is what dascore's spool makes of it: the patch its row's key
        names, read as the version recorded, its data id among its attrs; a
        missing patch where none is left; an error where the row records the
        file's one patch and the file now holds several.
        """
        before, after, outcomes = REWRITTEN[case]
        root = tmp_path / "rewritten"
        root.mkdir()
        path = root / "a.mseed"
        path.write_bytes(_channels(before))
        _python(root)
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
                    missing = isinstance(error, MissingPatchError)
                    assert isinstance(got, Exception)
                    assert isinstance(got, MissingPatchError) == missing
                    found.append("missing" if missing else "error")
                    continue
                np.testing.assert_array_equal(got["data"], np.asarray(patch.data))
                assert got["attrs"]["data_id"] == patch.attrs.data_id
                found.append(patch.attrs.tag[-1])
        assert found == outcomes * 2

    def test_counted_without_members(self, traces):
        """A select counts the rows it keeps, no member made."""
        decoded, rust = _decoded(lambda: _rust(traces, {"tag": "*BHN"}, members=False))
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
    times = START / SECOND + np.r_[np.arange(100) * 0.37, 100 + np.arange(100) * 0.41]
    data = replace("raw", np.ones((200, 3), "f4"))
    stepless = edited(tmp_path, "h5_simple_1.h5", data, replace("timestamp", times))
    shutil.move(stepless, root / STEPLESS)
    shutil.copy2(fetch(DASDAE), root / DASDAE)
    (root / NOTES).write_text("not data")
    return root


def _indexed_first(root, first):
    """The directory, its index built by the library `first` names."""
    if first == "rust":
        _rust(root, members=False)
    else:
        _python(root)
    return root


def _beyond(root):
    """Edit the index so one MiniSEED day's times hold more runs than it
    keeps, as a coordinate of more than `MAX_INDEX_RUNS` runs is stored:
    no kernel reads one.
    """
    sql = (
        "UPDATE coord_defs SET run_count = 300 WHERE coord_row IN ("
        "SELECT pc.coord_row FROM patch_coords pc "
        "JOIN patches p USING (patch_row) JOIN sources s USING (source_row) "
        "WHERE pc.coord_name = 'time' AND s.source_path = ?)"
    )
    with contextlib.closing(sqlite3.connect(root / INDEX)) as conn, conn:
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
    "tag first": (
        [({"tag": "*HHZ"}, False)],
        [("merge", "time")],
        lambda sp: sp.select(tag="*HHZ").chunk(time=None),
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
    files dasrust's planning opens, either library having built the index.
    """

    def _same(self, root, case):
        """The Rust API's merge of the directory is dasrust's, the DASDAE
        file's output aside: the files planning decodes, and the outputs,
        in order. The Rust API's first, so the rows it left provisional
        stand as it left them.
        """
        maps = dc.get_config().directory_index_map_dir
        steps, after, merged = MERGES[case]
        planned, _ = counted(lambda: RUST.open_spool(root, steps, False, maps, after))
        rust = RUST.open_spool(root, steps, False, maps, after, "iter")["answers"]
        _python(root)
        assert planned == counted(lambda: len(merged(dasrust.spool(root))))[0]
        python = [p for p in merged(dasrust.spool(root)) if _ours(p)]
        assert len(rust) == len(python)
        for got, patch in zip(rust, python, strict=True):
            MERGE._assert_same(got, patch)
        return planned

    @pytest.mark.parametrize("case", MERGES)
    @pytest.mark.parametrize("first", ["rust", "python"])
    def test_merges(self, days, first, case):
        """MiniSEED days with gaps and overlaps, the stepless file and the
        skipped DASDAE file among them.
        """
        root = _indexed_first(days, first)
        assert (DASDAE in _provisional(root)) == (first == "rust")
        planned = self._same(root, case)
        # planning opens the stepless file a selection of times cuts, and
        # no other
        assert planned == (case in CUT)

    @pytest.mark.parametrize("case", MERGES)
    def test_runs_beyond_the_index(self, days, case):
        """A row whose times hold more runs than its index keeps is opened
        to plan, as dasrust's planning opens it.
        """
        before = self._same(_indexed_first(days, "rust"), case)
        _beyond(days)
        planned = self._same(days, case)
        # opened where the merge reaches it, and not within the gap
        assert (planned > before) == (case != "selection in a gap")


class TestCategory:
    """What the Rust API's scans leave provisional for dasrust's."""

    def test_raw_and_unread_sources(self, registry):
        """A source of raw attrs, or of no patch, is provisional; complete
        reads' are ordinary rows.
        """
        shutil.copy2(fetch(DASDAE), registry / DASDAE)
        _rust(registry, members=False)
        sources = _sources(registry)
        assert all(mark == left for mark, left in sources.values())
        provisional = _provisional(registry)
        assert {NOTES, DASDAE, "prodml_2.0.h5", "conoco_segy_1.sgy"} <= provisional
        ordinary = {"etna_9n_3chan_10s.mseed", "h5_simple_1.h5", "PoroTomo_iDAS_1.h5"}
        assert not ordinary & provisional

    def test_sacs_and_traces_are_ordinary(self, sacs, traces):
        """MiniSEED's and SAC's rows are ordinary: only the files no kernel
        reads are provisional.
        """
        for root, unread in ((sacs, "no_samples.sac"), (traces, NOTES)):
            _rust(root, members=False)
            assert _provisional(root) == {unread}

    def test_ordinary_rows_are_dasruts(self, registry):
        """An ordinary row of the Rust API's is dasrust's row of the file."""
        _rust(registry, members=False)
        ordinary = set(_sources(registry)) - _provisional(registry)

        def kept(snapshot):
            return [s for s in snapshot[2] if dict(s[0])["source_path"] in ordinary]

        rust = kept(_snapshot(registry))
        (registry / INDEX).unlink()
        _python(registry)
        assert rust == kept(_snapshot(registry))


# The formats whose rows the Rust API leaves settled: those whose files'
# rows are dasrust's, table by table, for every registry file of the
# format and the edits below. Others are provisional, complete or not.
SETTLED = {"DASHDF5", "H5Simple", "MSEED", "SAC", "TDMS"}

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
    directory, in turn: the file's format, whether the Rust API's row is
    provisional, and both snapshots.
    """
    root = tmp_path / "alone"
    root.mkdir()
    name = place(root)
    _rust(root, members=False)
    form = dasrust.get_format(root / name)[0]
    provisional, rust = bool(_provisional(root)), _snapshot(root)
    (root / INDEX).unlink()
    _python(root)
    return form, provisional, rust, _snapshot(root)


class TestSettled:
    """A source the Rust API settles is the one dasrust's update makes, of
    the formats proven so, and no other.
    """

    def _check(self, form, provisional, rust, python):
        if form not in SETTLED:
            assert provisional, form
        if not provisional:
            assert rust == python

    @pytest.mark.parametrize("name", sorted(READ.NATIVE))
    def test_registry(self, tmp_path, name):
        """Each registry file the Rust API reads."""
        place = lambda root: shutil.copy2(fetch(name), root / name).name  # noqa: E731
        self._check(*_alone(tmp_path, place))

    @pytest.mark.parametrize("case", sorted(EDITED))
    def test_edited(self, tmp_path, case):
        """Registry files edited, which the Rust API settles as dasrust."""
        name, edit = EDITED[case]
        made = edited(tmp_path, name, edit)
        place = lambda root: shutil.copy2(made, root / name).name  # noqa: E731
        form, provisional, rust, python = _alone(tmp_path, place)
        assert not provisional
        self._check(form, provisional, rust, python)

    @pytest.mark.parametrize("case", sorted(SAC.WRITTEN))
    def test_sac(self, tmp_path, case):
        """The SAC files `test_sac` writes."""
        made = SAC.WRITTEN[case](tmp_path / f"{case}.sac")
        place = lambda root: shutil.copy2(made, root / made.name).name  # noqa: E731
        self._check(*_alone(tmp_path, place))

    def test_every_settled_format_is_seen(self, tmp_path):
        """Each format the Rust API settles has a file here it settles."""
        seen = set()
        for name in READ.NATIVE:
            if READ.NATIVE[name]:
                root = tmp_path / name
                root.mkdir()
                shutil.copy2(fetch(name), root / name)
                _rust(root, members=False)
                if not _provisional(root):
                    seen.add(dasrust.get_format(root / name)[0])
        assert seen | {"SAC"} == SETTLED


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
        spool of the directory's members names, as dasrust's directory
        spool does, their data dascore's. Under the hive folder dascore's
        directory spool names the overlap's otherwise (docs/deviations.md).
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
        assert ids["rust"] == ids["dasrust"] == ids["dascore memory"]
        merged = list(directory.chunk(time=None))
        assert len(rust) == len(merged)
        for got, patch in zip(rust, merged, strict=True):
            np.testing.assert_array_equal(got["data"], np.asarray(patch.data))
        shapes = [p["data"].shape for p in rust]
        # the overlap's output, its members cut by dascore's directory spool
        # before their hive pairs are stated
        overlap = [k for k, shape in enumerate(shapes) if shape == (1, 3500)]
        differs = [k for k in range(len(rust)) if ids["dascore"][k] != ids["rust"][k]]
        assert differs == (overlap if folder else [])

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
        tags = {
            "rust": [p["attrs"]["tag"] for p in rust],
            "dasrust": [p.attrs.tag for p in _python(root).chunk(time=None)],
            "dascore": [p.attrs.tag for p in dascore],
        }
        wanted = [f"XX.00.HH{channel}" for channel in WALKS[walk]]
        assert tags == {library: wanted for library in tags}


class TestPythonAfterRust:
    """The update dasrust makes of a directory the Rust API indexed first."""

    @pytest.mark.parametrize("name", ["registry", "traces", "sacs"])
    def test_rows_equal_a_python_only_update(self, request, name):
        """Its rows are those dasrust's update alone gives the directory, and
        no attr is left that only provisional rows brought.
        """
        root = request.getfixturevalue(name)
        _rust(root, members=False)
        _python(root)
        after = _snapshot(root)
        (root / INDEX).unlink()
        _python(root)
        assert after == _snapshot(root)

    def test_a_provisional_source_moved_is_read_where_it_went(self, registry, tmp_path):
        """A source the Rust API left provisional, then moved into a hive
        folder, is read by dasrust's update at its new path, its folder's
        pair with it: the index is the one dasrust's updates alone make,
        before the file was added and after it was moved.
        """
        name = "terra15_das_1_trimmed.hdf5"
        shutil.move(registry / name, tmp_path / name)
        _python(registry)
        shutil.move(tmp_path / name, registry / name)
        _rust(registry, members=False, update=True)
        assert _provisional(registry) == {name}
        (registry / "kind=moved").mkdir()
        (registry / name).rename(registry / "kind=moved" / name)
        rows = _rows(registry)
        _rust(registry, members=False, update=True)
        moved = f"kind=moved/{name}"
        assert _rows(registry)[moved] == rows[name]
        assert _provisional(registry) == {moved}
        # the folder's pair is the moved row's alone, provisional with it
        sql = "SELECT provisional FROM attr_meta WHERE attr_name = 'kind'"
        with contextlib.closing(sqlite3.connect(registry / INDEX)) as conn:
            assert conn.execute(sql).fetchall() == [(1,)]
        decoded = _decoded(lambda: _python(registry))[0]
        assert (decoded, _provisional(registry)) == (1, set())
        after = _snapshot(registry)
        (registry / INDEX).unlink()
        shutil.move(registry / moved, tmp_path / name)
        _python(registry)
        shutil.move(tmp_path / name, registry / moved)
        _python(registry)
        assert after == _snapshot(registry)

    def test_only_provisional_sources_are_scanned(self, registry, tmp_path):
        """On an index dasrust made, its update reads the provisional
        sources the Rust API added and no other: the rest keep their rows,
        and their files are not decoded.
        """
        aside = tmp_path / "aside"
        aside.mkdir()
        for name in READ.NATIVE:
            shutil.move(registry / name, aside / name)
        _python(registry)
        for name in READ.NATIVE:
            shutil.move(aside / name, registry / name)
        _rust(registry, members=False, update=True)
        rows = {p: r for p, (r, _) in _rows(registry).items()}
        ordinary = {p: r for p, r in rows.items() if p not in _provisional(registry)}
        decoded = _decoded(lambda: _python(registry))[0]
        after = {p: r for p, (r, _) in _rows(registry).items()}
        assert not _provisional(registry)
        assert {p: after[p] for p in ordinary} == ordinary
        (registry / INDEX).unlink()
        alone, _ = _decoded(lambda: _python(registry))
        # the notes dasrust indexed are no file a kernel decodes
        assert decoded == alone - len(set(ordinary) - {NOTES})

    def test_traces_are_not_read_again(self, traces):
        """MiniSEED's rows the Rust API adds to an index dasrust made stand:
        the update decodes no file, and the index is the one its update
        alone makes.
        """
        _python(traces)
        for k in range(3):
            _trace(traces / f"XX.NEW.00.HHZ.{k}.mseed", "NEW", "HHZ", k, seed=20 + k)
        _rust(traces, members=False, update=True)
        decoded, spool = _decoded(lambda: _python(traces))
        assert (decoded, len(spool)) == (0, len(TRACES) + 3)
        after = _snapshot(traces)
        # Windows removes no file that is open
        del spool
        (traces / INDEX).unlink()
        for k in range(3):
            (traces / f"XX.NEW.00.HHZ.{k}.mseed").rename(traces.parent / f"{k}.mseed")
        _python(traces)
        for k in range(3):
            (traces.parent / f"{k}.mseed").rename(traces / f"XX.NEW.00.HHZ.{k}.mseed")
        _python(traces)
        assert after == _snapshot(traces)


def _contents(root):
    """What dasrust's spool of a directory lists, with no update asked: its
    contents, in its order and its columns', and its unread sources.
    """
    spool = dasrust.spool(root)
    contents = spool.get_contents().drop(columns=["patch_row"], errors="ignore")
    return contents, sorted(p.name for p in spool.get_unread_sources())


class TestScoped:
    """dasrust's update of some paths over an index the Rust API built."""

    def test_its_paths_alone_are_read(self, traces):
        """It reads those paths alone, with no warning, and leaves the rest
        to dasrust's first update of the whole directory, which reads every
        file again.
        """
        _rust(traces, members=False)
        _trace(traces / "XX.NEW.00.HHZ.0.mseed", "NEW", "HHZ", 1)
        paths = ["XX.NEW.00.HHZ.0.mseed"]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            spool = dasrust.spool(traces)
            decoded, spool = _decoded(lambda: spool.update(paths=paths, progress=None))
        assert [str(w.message) for w in caught if "paths" in str(w.message)] == []
        assert (decoded, len(spool)) == (1, len(TRACES) + 1)
        assert _meta(traces, "last_indexed_ns") == (0,)
        decoded, _ = _decoded(lambda: _python(traces))
        assert decoded == len(TRACES) + 1


class TestAsItStands:
    """dasrust's spool reads an index the Rust API built or added to as it
    stands, scanning and writing nothing, and shows its rows as the Rust API
    shows them, those left provisional too, until `update()` reads those
    again.
    """

    def test_a_read_sees_what_the_rust_api_shows(self, registry):
        """The registry's files, most left provisional with raw attrs: the
        rows, members, unread files and selects of the Rust API's spool.
        """
        rust = _rust(registry)
        provisional = _provisional(registry)
        assert len(provisional) > 1
        stat = _stat(registry / INDEX)
        decoded, _ = counted(lambda: len(dasrust.spool(registry)))
        spool = dasrust.spool(registry)
        assert (decoded, _stat(registry / INDEX)) == (0, stat)
        assert _provisional(registry) == provisional
        assert len(spool) == rust["len"]
        _same_members(rust, _members(spool))
        unread = [Path(p).name for p in spool.get_unread_sources()]
        assert unread == [Path(p).name for p, _ in rust["skipped"]] == [NOTES]
        for select in ({"gauge_length": (0, 20)}, {"cpu_timestamp": (0, None)}):
            rust = _rust(registry, select, members=False)
            assert len(dasrust.spool(registry).select(**select)) == rust["len"]

    def test_an_update_reads_what_the_rust_api_left(self, traces):
        """Files the Rust API added to dasrust's index, provisional, stay so
        through a spool's reads, and its update reads them, and only them,
        as dasrust's update after adding them reads them: the index is the
        one it makes.
        """
        _python(traces)
        rows = _rows(traces)
        for k in range(2):
            shutil.copy2(fetch("silixa_h5_idas2_1.h5"), traces / f"silixa_{k}.h5")
        shutil.copy2(fetch(DASDAE), traces / "event.h5")
        _rust(traces, members=False, update=True)
        added = ["silixa_0.h5", "silixa_1.h5", "event.h5"]
        assert _provisional(traces) == set(added)
        stat = _stat(traces / INDEX)
        decoded, _ = counted(lambda: dasrust.spool(traces).get_contents())
        assert (decoded, _stat(traces / INDEX)) == (0, stat)
        assert _provisional(traces) == set(added)
        assert len(dasrust.spool(traces)) == len(TRACES) + 2
        decoded, _ = counted(lambda: dasrust.spool(traces).update(progress=None))
        assert _provisional(traces) == set()
        assert len(dasrust.spool(traces)) == len(TRACES) + 3
        assert {p: r for p, r in _rows(traces).items() if p in rows} == rows
        after = _snapshot(traces)
        (traces / INDEX).unlink()
        for name in added:
            (traces / name).rename(traces.parent / name)
        _python(traces)
        for name in added:
            (traces.parent / name).rename(traces / name)
        # the same decodes, in the same walk: the Silixa files, and again
        # one read ahead under a reader hint the DASDAE file changed, where
        # readdir lists it between them
        assert counted(lambda: _python(traces))[0] == decoded
        assert after == _snapshot(traces)

    def test_a_directory_the_rust_api_indexed_alone(self, tmp_path):
        """DASDAE files, which the Rust API reads none of: no member and
        unread until an update, which makes them dasrust's spool's as if it
        alone had indexed them.
        """
        root = tmp_path / "events"
        root.mkdir()
        for k in range(3):
            shutil.copy2(fetch(DASDAE), root / f"event_{k}.h5")
        opened = _rust(root, members=False)
        assert (opened["len"], len(opened["skipped"])) == (0, 3)
        seen, unread = _contents(root)
        assert (len(seen), len(unread), len(_provisional(root))) == (0, 3, 3)
        _python(root)
        seen, unread = _contents(root)
        assert (len(seen), unread, _provisional(root)) == (3, [], set())
        (root / INDEX).unlink()
        alone, unread_alone = _contents(root)
        pd.testing.assert_frame_equal(seen, alone)
        assert unread == unread_alone

    @pytest.mark.parametrize("name", ["registry", "traces", "sacs"])
    def test_columns_follow_dasrusts_order(self, request, name):
        """After a Rust open, the contents an update gives have their
        columns in the order of dasrust's spool alone, unsorted.
        """
        root = request.getfixturevalue(name)
        _rust(root, members=False)
        _python(root)
        seen, unread = _contents(root)
        (root / INDEX).unlink()
        alone, unread_alone = _contents(root)
        assert list(seen.columns) == list(alone.columns)
        pd.testing.assert_frame_equal(seen, alone)
        assert unread == unread_alone

    def test_an_attr_only_provisional_rows_hold_goes_with_them(self, registry):
        """An attr only provisional rows hold selects as the Rust API's does
        until the update, which leaves it no row and no column.
        """
        _rust(registry, members=False)
        assert len(dasrust.spool(registry).select(cpu_timestamp=(0, None))) == 1
        match = "'cpu_timestamp' is neither an attribute"
        with pytest.raises(InvalidSpoolQueryError, match=match):
            _python(registry).select(cpu_timestamp=(0, None))

    def test_a_read_only_spool_reads_an_index_the_rust_api_built(self, traces):
        """A read-only spool of an index file, which refuses one whose first
        update never finished, as dascore's does, reads one the Rust API's
        first update finished, as it stands.
        """
        _rust(traces, members=False)
        stat = _stat(traces / INDEX)
        assert len(dasrust.spool(index=traces / INDEX)) == len(TRACES)
        assert _stat(traces / INDEX) == stat


class TestPythonRows:
    """The rows dasrust indexed, read by the Rust API."""

    def test_rows_of_formats_read_natively_are_members(self, registry):
        """The rows dasrust made of formats a native kernel reads are
        members, read from their files; DASDAE's is skipped; nothing is
        scanned again.
        """
        shutil.copy2(fetch(DASDAE), registry / DASDAE)
        spool = _python(registry)
        rust = _rust(registry)
        assert rust["scanned"] == 0
        _same_members(rust, _members(spool, lambda form: form != "DASDAE"))
        why = dict(rust["skipped"])[str(registry / DASDAE)]
        assert why == "it is DASDAE 1, which needs dascore's reader"

    def test_rows_dascore_read_are_skipped(self, tmp_path):
        """A file of a format a kernel reads that the kernel declines, which
        dasrust read with dascore's reader, is no member but skipped.
        """
        root = tmp_path / "data"
        root.mkdir()
        cf = set_attr("time", "units", "seconds since 2020-01-01")
        shutil.copy2(edited(tmp_path, "h5_simple_2.h5", cf), root / "cf.h5")
        shutil.copy2(fetch("h5_simple_1.h5"), root / "plain.h5")
        spool = _python(root)
        assert len(spool) == 2
        rust = _rust(root)
        assert (rust["scanned"], rust["len"]) == (0, 1)
        paths = spool.get_contents()["source_path"]
        plain = [m for m, path in zip(_members(spool), paths) if path == "plain.h5"]
        _same_members(rust, plain)
        why = "it was read by dascore's reader"
        assert rust["skipped"] == [(str(root / "cf.h5"), why)]

    def test_a_folder_dasrust_indexed_whole_and_unread_is_kept(self, traces):
        """A folder dasrust indexed as one source that gave no patch, as it
        indexes a directory format it cannot read, is kept as it is: not
        walked into, its row not dropped.
        """
        _python(traces)
        folder = traces / "kind=raw"
        stat = folder.stat()
        with contextlib.closing(sqlite3.connect(traces / INDEX)) as conn, conn:
            conn.execute("DELETE FROM sources WHERE source_path LIKE 'kind=raw/%'")
            conn.execute(
                "INSERT INTO sources (base_uri, source_path, mtime_ns, size_bytes, "
                "path_attrs) VALUES ('', 'kind=raw', ?, ?, NULL)",
                (stat.st_mtime_ns, stat.st_size),
            )
        rows = _rows(traces)
        rust = _rust(traces, members=False)
        assert rust["scanned"] == 0
        assert _rows(traces) == rows
        why = dict(rust["skipped"])[str(folder)]
        assert why == "dascore's reader read it as one source, which held no patch"

    def test_an_unchanged_directory_is_not_scanned(self, traces):
        """The index dasrust made of an unchanged directory is read as it is."""
        _python(traces)
        decoded, rust = _decoded(lambda: _rust(traces, members=False))
        assert (decoded, rust["scanned"], rust["len"]) == (0, 0, len(TRACES))


# What version 4 added to version 3's schema, as its statements spell it.
SINCE_3 = [
    ', "provisional" INTEGER',
    ', "native" INTEGER',
    ", CHECK (provisional IS NULL OR provisional IN (0, 1))",
    ", CHECK (native IS NULL OR native IN (0, 1))",
    ', "min_reader_version" INTEGER',
    ', "native_indexed_ns" INTEGER',
]


def _version_3(index):
    """An index made version 3 again: its tables less what 4 added, their
    rows kept.
    """
    with contextlib.closing(sqlite3.connect(index)) as conn:
        conn.execute("PRAGMA foreign_keys = OFF")
        # a table renamed leaves the references to it in others as they are
        conn.execute("PRAGMA legacy_alter_table = ON")
        conn.execute("DROP INDEX idx_sources_provisional")
        triggers = conn.execute(
            "SELECT name, sql FROM sqlite_master WHERE type = 'trigger'"
        ).fetchall()
        for name, _ in triggers:
            conn.execute(f"DROP TRIGGER {name}")
        made = conn.execute(
            "SELECT name, sql FROM sqlite_master "
            "WHERE type = 'table' AND name != 'attrs'"
        ).fetchall()
        for name, sql in made:
            older = sql
            for added in SINCE_3:
                older = older.replace(added, "")
            if older == sql:
                continue
            kept = [
                r[1]
                for r in conn.execute(f"PRAGMA table_info({name})")
                if f'"{r[1]}"' in older
            ]
            columns = ", ".join(f'"{c}"' for c in kept)
            conn.execute(f"ALTER TABLE {name} RENAME TO old_{name}")
            conn.execute(older)
            conn.execute(
                f"INSERT INTO {name} ({columns}) SELECT {columns} FROM old_{name}"
            )
            conn.execute(f"DROP TABLE old_{name}")
        for _, sql in triggers:
            conn.execute(sql)
        conn.execute("UPDATE meta_data SET index_version = 3")
        conn.commit()


def _meta(root, *columns):
    with contextlib.closing(sqlite3.connect(root / INDEX)) as conn:
        sql = f"SELECT {', '.join(columns)} FROM meta_data"
        return conn.execute(sql).fetchone()


# The directory dasrust 0.0.1 indexed (`tests/data/index_0_0_1.py`): its
# index of version 3, a file a kernel declines among its files.
RELEASED = Path(__file__).parents[1] / "data" / "index_0_0_1"
DECLINED = "text_with_numbers.mseed"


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


def _readers(root):
    """Each source's recorded reader: 1 a kernel, 0 dascore's, None none."""
    with contextlib.closing(sqlite3.connect(root / INDEX)) as conn:
        return dict(conn.execute("SELECT source_path, native FROM sources"))


# Elsewhere dasrust 0.0.1's ids were dascore's, so the Rust API's update
# leaves the rows it keeps settled.
VERBATIM = pytest.mark.skipif(sys.platform != "win32", reason="0.0.1's ids held")


class TestSchema:
    """The index's version is 4: a version 3 index is added to in place, an
    older one is built again, and a newer one is read where it says this
    version reads it.
    """

    def test_version(self, traces):
        """The Rust API writes version 4, read by version 4 on."""
        _rust(traces, members=False)
        meta = _meta(traces, "what_is_this", "index_version", "min_reader_version")
        assert meta == ("dasrust_spool_index", 4, 4)

    @pytest.mark.parametrize("first", ["rust", "python", "python unupdated"])
    def test_a_version_3_index_is_kept(self, registry, first):
        """A version 3 index, made by dasrust's Python, keeps its rows,
        whichever library opens it first: an open reads no file, and
        dasrust's first update reads each again, once, as building the
        index read them, to record which reader read it.
        """
        built, _ = _decoded(lambda: _python(registry))
        rows, snapshot = _rows(registry), _snapshot(registry)
        _version_3(registry / INDEX)
        with contextlib.closing(sqlite3.connect(registry / INDEX)) as conn:
            columns = [r[1] for r in conn.execute("PRAGMA table_info(sources)")]
        assert "provisional" not in columns
        if first == "rust":
            decoded, opened = _decoded(lambda: _rust(registry, members=False))
            assert opened["scanned"] == 0
        elif first == "python":
            decoded, _ = _decoded(lambda: _python(registry))
            assert decoded == built
            # its patches' rows written again, as they were
            assert _snapshot(registry) == snapshot
            rows = _rows(registry)
            decoded, _ = _decoded(lambda: _python(registry))
        else:
            decoded, spool = _decoded(lambda: dasrust.spool(registry))
            assert len(spool) == sum(len(p.split(",")) for _, p in rows.values() if p)
        assert decoded == 0
        assert _rows(registry) == rows
        assert _meta(registry, "index_version", "min_reader_version") == (4, 4)

    @pytest.mark.parametrize("first", ["rust", "python"])
    def test_an_older_index_is_rebuilt(self, traces, first):
        """An index of version 2 is built again by whichever opens it."""
        _python(traces)
        with contextlib.closing(sqlite3.connect(traces / INDEX)) as conn:
            conn.execute("UPDATE meta_data SET index_version = 2")
            conn.commit()
        if first == "rust":
            assert _rust(traces, members=False)["scanned"] == len(TRACES) + 1
        else:
            assert len(_python(traces)) == len(TRACES)
        assert _meta(traces, "index_version") == (4,)
        assert _rust(traces, members=False)["scanned"] == 0

    def test_a_newer_index_is_read_where_it_says_so(self, traces):
        """An index a later version made, adding a column to every table and
        saying version 4 reads it, is read and written as it is, by each
        library's update a file that brings an attr; one asking a newer
        reader is refused.
        """
        _python(traces)
        with contextlib.closing(sqlite3.connect(traces / INDEX)) as conn:
            named = "SELECT name FROM sqlite_master WHERE type = 'table'"
            tables = [name for (name,) in conn.execute(named)]
            for name in tables:
                conn.execute(f"ALTER TABLE {name} ADD COLUMN later TEXT")
            conn.execute("UPDATE meta_data SET index_version = 5")
            conn.commit()
        assert {"attr_meta", "coord_variants", "patch_row_floor"} < set(tables)
        _trace(traces / "site=a/XX.NEW.00.HHZ.0.mseed", "NEW", "HHZ", 1)
        opened = _rust(traces, members=False, update=True)
        assert (opened["scanned"], opened["len"]) == (1, len(TRACES) + 1)
        _trace(traces / "shot=b/XX.NEW.00.HHZ.1.mseed", "NEW", "HHZ", 3)
        assert len(_python(traces)) == len(TRACES) + 2
        assert _rust(traces, {"shot": "b"}, members=False)["len"] == 1
        assert len(dasrust.spool(traces).select(site="a")) == 1
        assert _meta(traces, "index_version") == (5,)
        with contextlib.closing(sqlite3.connect(traces / INDEX)) as conn:
            conn.execute("UPDATE meta_data SET min_reader_version = 5")
            conn.commit()
        with pytest.raises(Exception, match="written by a newer dasrust"):
            _rust(traces, members=False)
        with pytest.raises(Exception, match="written by a newer dasrust"):
            len(dasrust.spool(traces))

    @pytest.mark.parametrize("first", ["rust", "python"])
    def test_the_index_dasrust_0_0_1_wrote(self, tmp_path, first):
        """The index dasrust 0.0.1 wrote, of a file a kernel declines that
        dascore's reader read: it is read as it stands, the declined file's
        row a missing member to the Rust API, until the first update, either
        library's, reads each file again, once, and records its reader. The
        Rust API then leaves the declined file out, as dascore's reader's.
        """
        root = _released(tmp_path)
        maps = dc.get_config().directory_index_map_dir
        each = RUST.open_spool(root, [], False, maps, None, "each")
        missing = [a for a in each["answers"] if isinstance(a, MissingPatchError)]
        assert (each["len"], len(missing)) == (3, 1)
        declined = f"{root / DECLINED} was not read: text with numbers."
        assert str(missing[0]).startswith(declined)
        loaded = RUST.open_spool(root, [], False, maps, None, "load_all")["answers"]
        assert len(loaded) == 2
        assert set(_readers(root).values()) == {None}
        update = {"rust": lambda: _rust(root, members=False, update=True)}
        update["python"] = lambda: _python(root)
        decoded, _ = _decoded(update[first])
        assert decoded == 2
        readers = {"ok.mseed": 1, "station=ANMO/hive.mseed": 1, DECLINED: 0}
        assert _readers(root) == readers
        rust = _rust(root, members=False)
        assert rust["len"] == 2
        skipped = [(Path(p).name, why) for p, why in rust["skipped"]]
        assert skipped == [(DECLINED, "it was read by dascore's reader")]
        assert len(dasrust.spool(root)) == 3
        for again in update.values():
            assert _decoded(again)[0] == 0

    @pytest.mark.parametrize("first", ["python", pytest.param("rust", marks=VERBATIM)])
    def test_ids_of_another_path(self, registry, first):
        """A version 3 index whose ids are not of the paths dascore hashes,
        as dasrust 0.0.1's on Windows: dasrust's first update gives each row
        the ids of its read, and so it does after an update of the Rust
        API's, which keeps what it cannot settle as it stands.
        """
        _python(registry)
        built = _snapshot(registry)
        _version_3(registry / INDEX)
        with contextlib.closing(sqlite3.connect(registry / INDEX)) as conn:
            named = (
                "SELECT column_name FROM attr_meta "
                "WHERE attr_name IN ('origin_id', 'data_id')"
            )
            for (column,) in conn.execute(named).fetchall():
                conn.execute(f"UPDATE attrs SET \"{column}\" = 'other'")
            conn.commit()
        if first == "rust":
            _rust(registry, members=False, update=True)
        _python(registry)
        assert _snapshot(registry) == built

    def test_a_read_only_archive_dasrust_0_0_1_indexed(self, tmp_path):
        """The same, an archive that cannot be written: both libraries read
        its index as it stands, nothing added to the file, and their updates,
        nothing changed, leave it so. The Rust API's members leave out the
        declined file's, as missing.
        """
        root = _released(tmp_path)
        before = (root / INDEX).read_bytes()
        maps = dc.get_config().directory_index_map_dir
        paths = [root, *root.rglob("*")]
        for path in paths:
            path.chmod(0o555 if path.is_dir() else 0o444)
        try:
            if os.access(root, os.W_OK):
                pytest.skip("the filesystem lets a read-only directory be written")
            assert _rust(root, members=False)["len"] == 3
            loaded = RUST.open_spool(root, [], False, maps, None, "load_all")
            assert len(loaded["answers"]) == 2
            assert len(dasrust.spool(root)) == 3
            assert _rust(root, members=False, update=True)["len"] == 3
            assert len(_python(root)) == 3
            assert (root / INDEX).read_bytes() == before
        finally:
            for path in paths:
                path.chmod(0o755 if path.is_dir() else 0o644)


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
        assert not (traces / INDEX).exists()
        opened = _rust(traces, members=False)
        assert (opened["scanned"], opened["len"]) == (len(TRACES) + 1, len(TRACES))
        assert (traces / INDEX).exists()

    @pytest.mark.parametrize("first", ["rust", "python"])
    def test_an_index_is_read_as_it_stands(self, traces, first):
        """A directory changed since its index was made, by either library:
        the open scans and writes nothing, and its rows are those dasrust's
        spool lists before an update.
        """
        _rust(traces, members=False) if first == "rust" else _python(traces)
        _changed(traces)
        stat = _stat(traces / INDEX)
        decoded, opened = _decoded(lambda: _rust(traces, members=False))
        assert (decoded, opened["scanned"], opened["len"]) == (0, 0, len(TRACES))
        assert _stat(traces / INDEX) == stat
        assert opened["len"] == len(dasrust.spool(traces))
        # members of the files unchanged read as dasrust's
        kept = {"tag": "XX.00.BHN"}
        rows = _python(traces).select(**kept)
        _same_members(_rust(traces, kept, update=True), _members(rows))

    def test_an_index_whose_first_update_never_finished_is_built(self, traces):
        """An index whose first update was cut short, its last batch not
        written, is finished: the files it did not reach are scanned, as
        dasrust's spool scans them when its rows are first read.
        """
        _rust(traces, members=False)
        with contextlib.closing(sqlite3.connect(traces / INDEX)) as conn, conn:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("DELETE FROM sources WHERE source_path LIKE 'kind=raw/%'")
            conn.execute("UPDATE meta_data SET native_indexed_ns = 0")
        opened = _rust(traces, members=False)
        cut = len(list((traces / "kind=raw").iterdir()))
        assert (opened["scanned"], opened["len"]) == (cut, len(TRACES))
        assert _meta(traces, "native_indexed_ns")[0] > 0

    def test_a_read_only_archive(self, traces):
        """An archive its index sits in that cannot be written, its files
        changed since: the open lists and loads as the index stands, and an
        update is refused as dasrust's is, naming the index.
        """
        _python(traces)
        _trace(traces / "XX.NEW.00.HHZ.0.mseed", "NEW", "HHZ", 1)
        os.utime(traces / "XX.ANMO.00.HHZ.0.mseed", ns=(0, 0))
        paths = [traces, *traces.rglob("*")]
        for path in paths:
            path.chmod(0o555 if path.is_dir() else 0o444)
        try:
            if os.access(traces, os.W_OK):
                pytest.skip("the filesystem lets a read-only directory be written")
            stat = _stat(traces / INDEX)
            rust = _rust(traces)
            assert (rust["scanned"], rust["len"]) == (0, len(TRACES))
            _same_members(rust, _members(dasrust.spool(traces)))
            assert _stat(traces / INDEX) == stat
            refused = f"Cannot write the index {traces / INDEX}: attempt to write a"
            refused = f"^{re.escape(refused)} readonly database$"
            with pytest.raises(dc.exceptions.InvalidIndexError, match=refused):
                _python(traces)
            with pytest.raises(dc.exceptions.InvalidIndexError, match=refused):
                _rust(traces, members=False, update=True)
        finally:
            for path in paths:
                path.chmod(0o755 if path.is_dir() else 0o644)

    def test_a_read_only_archive_the_rust_api_built(self, traces):
        """One the Rust API built: dasrust's update, nothing changed, leaves
        it as it stands, as the Rust API's does, though it would read every
        file again were the index writable.
        """
        _rust(traces, members=False)
        paths = [traces, *traces.rglob("*")]
        for path in paths:
            path.chmod(0o555 if path.is_dir() else 0o444)
        try:
            if os.access(traces, os.W_OK):
                pytest.skip("the filesystem lets a read-only directory be written")
            stat = _stat(traces / INDEX)
            decoded, spool = _decoded(lambda: _python(traces))
            assert (decoded, len(spool)) == (0, len(TRACES))
            assert _stat(traces / INDEX) == stat
            assert _rust(traces, members=False, update=True)["scanned"] == 0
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
        selected = [({"tag": "XX.00.HHZ"}, False)]
        with pytest.raises(dc.exceptions.InvalidSpoolError) as python:
            dasrust.spool(root).select(tag="XX.00.HHZ").update()
        for steps, after in [(selected, []), ([], [("merge", "time")])]:
            after = [*after, ("update",)]
            with pytest.raises(dc.exceptions.InvalidSpoolError) as rust:
                RUST.open_spool(root, steps, False, maps, after)
            assert str(rust.value) == str(python.value)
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
    """The Rust API keeps a directory's index where dasrust keeps it."""

    def test_an_unwritable_directory_is_indexed_in_the_map(self, traces, tmp_path):
        """Its index is dasrust's fallback under its map, which dasrust then
        reads as its own.
        """
        traces.chmod(0o555)
        try:
            if os.access(traces, os.W_OK):
                pytest.skip("the filesystem lets a read-only directory be written")
            with dc.config_context(directory_index_map_dir=tmp_path / "maps"):
                assert _rust(traces, members=False)["len"] == len(TRACES)
                held = list(
                    (tmp_path / "maps" / ".dasrust").glob(".dasrust_index_*.sqlite3")
                )
                assert len(held) == 1
                assert not (traces / INDEX).exists()
                spool = _python(traces)
                assert len(spool) == len(TRACES)
                assert spool.indexer.index_path == held[0]
                assert list((tmp_path / "maps" / ".dasrust").glob("*.sqlite3")) == held
        finally:
            traces.chmod(0o755)

    def test_a_mapped_index_is_opened(self, traces, tmp_path):
        """An index dasrust was given, and mapped, is the one opened."""
        index = tmp_path / "elsewhere.sqlite3"
        with dc.config_context(directory_index_map_dir=tmp_path / "maps"):
            dasrust.spool(traces, index_path=index).update(progress=None)
            decoded, rust = _decoded(lambda: _rust(traces, members=False))
        assert (decoded, rust["scanned"], rust["len"]) == (0, 0, len(TRACES))
        assert not (traces / INDEX).exists()

    def test_python_and_rust_share_a_custom_map(self, traces, tmp_path):
        """The Rust API, given the map folder dasrust's Python's config
        sets, and dasrust's Python keep an unwritable directory's index in
        one file there.
        """
        maps = tmp_path / "maps"
        traces.chmod(0o555)
        old = dc.get_config()
        try:
            if os.access(traces, os.W_OK):
                pytest.skip("the filesystem lets a read-only directory be written")
            dc.set_config(directory_index_map_dir=maps)
            assert len(_python(traces)) == len(TRACES)
            dc.set_config(old)
            held = list((maps / ".dasrust").glob(".dasrust_index_*.sqlite3"))
            assert len(held) == 1
            opened = RUST.open_spool(traces, [], False, maps)
            assert (opened["scanned"], opened["len"]) == (0, len(TRACES))
            assert list((maps / ".dasrust").glob(".dasrust_index_*.sqlite3")) == held
        finally:
            dc.set_config(old)
            traces.chmod(0o755)


class TestDecode:
    """The Rust API reads a directory under the decode its index records."""

    def test_a_python_max_shift_is_kept(self, registry, tmp_path):
        """An index dasrust made under another `max_shift` is read as it
        is, no file scanned again, and a file added is read under it as
        dasrust reads it.
        """
        added = "h5_simple_1.h5"

        def without():
            shutil.move(registry / added, tmp_path / added)
            with dc.config_context(max_shift=0.3):
                _python(registry)
            rows = _rows(registry)
            shutil.move(tmp_path / added, registry / added)
            return rows

        rows = without()
        opened = _rust(registry, members=False, update=True)
        assert opened["scanned"] == 1
        assert {p: r for p, r in _rows(registry).items() if p != added} == rows
        assert _meta(registry, "snap", "max_shift") == ("null", 0.3)
        assert not _provisional(registry) & {added}
        rust = _snapshot(registry)
        # dasrust adds the file last too: the order its walk meets it in
        # among the others, which a file system decides, orders the attrs
        (registry / INDEX).unlink()
        without()
        with dc.config_context(max_shift=0.3):
            _python(registry)
        assert rust == _snapshot(registry)

    def test_a_python_snap_is_kept(self, traces):
        """An index dasrust made under a snap of its own is not scanned
        again: its rows, which dascore's readers made, are skipped, and a
        file added is left to dasrust, which reads it under that snap.
        """
        dasrust.spool(traces, snap=True).update(progress=None)
        rows = _rows(traces)
        new = traces / "XX.NEW.00.HHZ.0.mseed"
        _trace(new, "NEW", "HHZ", 1)
        opened = _rust(traces, members=False, update=True)
        assert (opened["scanned"], opened["len"]) == (1, 0)
        why = dict(opened["skipped"])
        snapped = (
            "its index reads files under snap=true, which only dascore's readers "
            "read under"
        )
        assert why.pop(str(new)) == snapped
        assert "undecided" in why.pop(str(traces / NOTES))
        assert set(why.values()) == {"it was read by dascore's reader"}
        assert {p: r for p, r in _rows(traces).items() if "NEW" not in p} == rows
        assert _meta(traces, "snap") == ("true",)
        spool = dasrust.spool(traces, snap=True).update(progress=None)
        assert len(spool) == len(TRACES) + 1


class TestDeviations:
    """Where the Rust API's directory spools differ from dascore's."""

    def test_a_directory_format_is_walked(self, tmp_path):
        """A Zarr store is one source to dascore, which reads it. The Rust
        API walks into one dasrust has not indexed, and skips each file it
        holds; one dasrust has indexed it leaves as dasrust indexed it.
        """
        dc.write(dc.get_example_patch(), tmp_path / "store.zarr", "ZARR")
        rust = _rust(tmp_path, members=False)
        assert rust["len"] == 0
        skipped = {Path(p).relative_to(tmp_path).parts[0] for p, _ in rust["skipped"]}
        assert skipped == {"store.zarr"}
        assert len(rust["skipped"]) > 1
        assert len(_python(tmp_path)) == 1
        rust = _rust(tmp_path, members=False)
        assert (rust["scanned"], rust["len"]) == (0, 0)
        why = "it is ZARR 3, which needs dascore's reader"
        assert rust["skipped"] == [(str(tmp_path / "store.zarr"), why)]
        assert len(dasrust.spool(tmp_path)) == 1

    def test_files_only_dascore_reads_are_skipped(self, tmp_path):
        """A DASDAE file, which dascore reads, holds no member here."""
        shutil.copy2(fetch(DASDAE), tmp_path / "event.h5")
        rust = _rust(tmp_path, members=False)
        assert rust["len"] == 0
        assert "DASDAE" in rust["skipped"][0][1]
        assert len(_python(tmp_path)) == 1

    def test_raw_attrs_select_as_read_until_updated(self, registry):
        """A select of the Rust API reads the attrs of a format whose read
        gives them raw as read, until dasrust's update replaces its rows:
        then it selects as dasrust's spool does.
        """
        gauge = {"gauge_length": (0, 20)}
        before = _rust(registry, gauge, members=False)["len"]
        python = len(_python(registry).select(**gauge))
        after = _rust(registry, gauge, members=False)["len"]
        assert (before < python, after) == (True, python)
