"""
A merge of members a view's selections cut, which dascore makes of its
members loaded as patches: made from the members' index rows as that merge
makes it, for each native format whose members are made from their rows;
where the rows cannot say, the members load as patches.
"""

import re
import shutil
import warnings
from dataclasses import dataclass
from pathlib import Path

import dascore
import h5py
import numpy as np
import pytest
from dascore.io._index.catalog import FileResolver
from dascore.io.core import FiberIO
from dascore.utils.downloader import fetch

import dasrust
from boundary import assert_same, run

# A date and time as the formats state them: ISO's, or day first.
STAMP = re.compile(
    r"(?P<y>\d{4})-(?P<m>\d{2})-(?P<d>\d{2})(?P<sep>[ T])"
    r"(?P<clock>\d{2}:\d{2}:\d{2})(?:\.(?P<frac>\d+))?"
    r"|(?P<d2>\d{2})/(?P<m2>\d{2})/(?P<y2>\d{4}) "
    r"(?P<clock2>\d{2}:\d{2}:\d{2})(?:\.(?P<frac2>\d+))?"
)


def _later(text: str, ns: int) -> str:
    """A stated time `ns` nanoseconds later, written as it was."""
    match = STAMP.search(text)
    g = {k: v for k, v in match.groupdict().items() if v is not None}
    y, m, d = g.get("y", g.get("y2")), g.get("m", g.get("m2")), g.get("d", g.get("d2"))
    clock, frac = g.get("clock", g.get("clock2")), g.get("frac", g.get("frac2", ""))
    at = np.datetime64(f"{y}-{m}-{d}T{clock}.{frac.ljust(9, '0')[:9]}", "ns")
    date, clock = str(at + np.timedelta64(ns, "ns")).split("T")
    clock, digits = clock.split(".")
    assert not digits[len(frac) :].strip("0"), "the shift is finer than the text"
    y, m, d = date.split("-")
    new = f"{y}-{m}-{d}{g['sep']}{clock}" if "sep" in g else f"{d}/{m}/{y} {clock}"
    new += f".{digits[: len(frac)]}" if frac else ""
    return text[: match.start()] + new + text[match.end() :]


def _stamps(where, *names):
    """An edit moving the times the attrs `names` of `where` state."""

    def edit(h5, ns):
        for name in names:
            raw = h5[where].attrs[name]
            text = _later(raw.decode() if isinstance(raw, bytes) else str(raw), ns)
            h5[where].attrs[name] = np.bytes_(text) if isinstance(raw, bytes) else text

    return edit


def _stamp_data(where):
    """An edit moving the times the text dataset `where` holds."""

    def edit(h5, ns):
        h5[where][...] = [_later(x.decode(), ns).encode() for x in h5[where][()]]

    return edit


def _plus(where, per_second, attr=None):
    """An edit moving the times a dataset (or one attr) counts."""

    def edit(h5, ns):
        node = h5[where]
        if attr is not None:
            node.attrs[attr] = node.attrs[attr] + ns / 1e9
        elif node.dtype.kind == "f":
            node[...] = node[()] + ns / 1e9 * per_second
        else:
            node[...] = node[()] + ns * per_second // 1_000_000_000

    return edit


def _no_pulse_rate(h5, ns):
    del h5["Acquisition"].attrs["PulseRate"]


RAW, FBE, PARTS = "Acquisition/Raw[0]", "Acquisition/Processed/Fbe[0]", "PartStartTime"
MEASURED = _stamps("Acquisition", "MeasurementStartTime")
PRODML = "prodml_2.1.h5"
# Each native format whose later members are made from their index rows,
# and how a copy of its file moves along time. PRODML's stock files state a
# pulse rate whose type the row cannot tell, so its copies state none.
SHIFTS = {
    "febus_1.h5": [_plus("fa1-21060063/Source1/time", 1)],
    "terra15_das_1_trimmed.hdf5": [
        _plus("velocity/gps_time", 1),
        _plus("velocity/posix_time", 1),
    ],
    "opto_das_1.hdf5": [_plus("header/time", 1)],
    "silixa_h5_1.hdf5": [
        _stamps("Acoustic", "GPSTimeStamp", "CPUTimeStamp", "ISO8601 Timestamp")
    ],
    "ap_sensing_1.hdf5": [_stamp_data("Metadata/Timestamp")],
    "neubrex_das_1.h5": [
        _stamps(
            "Acoustic", "GPSTimeStamp(UTC)", "CPUTimeStamp(UTC)", "ISO8601TimeStamp"
        )
    ],
    "optasense_odh4_1.h5": [_stamps("/", "starttime", "endtime")],
    "nokia_ofdr_downsampled_1.h5": [_plus("data", 1, attr="stream.proc_start")],
    "prodml_fbe_1.h5": [
        _plus(f"{FBE}/FbeDataTime", 1_000_000),
        _stamps(f"{FBE}/FbeDataTime", PARTS, "PartEndTime", "StartTime"),
        *(_stamps(f"{FBE}/FbeData[{k}]", PARTS, "PartEndTime") for k in range(5)),
        MEASURED,
    ],
    "prodml_2.1.h5": [
        _no_pulse_rate,
        _plus(f"{RAW}/RawDataTime", 1_000_000),
        _stamps(f"{RAW}/RawDataTime", PARTS, "PartEndTime", "StartTime"),
        _stamps(f"{RAW}/RawData", PARTS, "PartEndTime"),
        MEASURED,
    ],
}


@dataclass
class Members:
    """Three members consecutive along time, a folder for each library,
    and each member's first and last time and the distance they span.
    """

    name: str
    folders: dict
    starts: list
    ends: list
    distance: tuple
    # FBE's files hold a patch per band; a merge takes one
    band: tuple | None = None


def _marked(h5, k: int):
    """Each array of a copy's samples moved by k, so each member's are its own."""

    def mark(_, node):
        if (
            isinstance(node, h5py.Dataset)
            and node.ndim > 1
            and node.dtype.kind in "iuf"
        ):
            node[...] = node[()] + k

    h5.visititems(mark)


def _write_members(root: Path, name: str, edits=(), last=()) -> Members:
    """Three copies of a registry file, each after the one before, each
    edited by `edits` and the last by `last` too.
    """
    scanned = dascore.scan(fetch(name))[0]
    time = scanned.coords["time"]
    ns = int((time.max - time.min + time.step) / np.timedelta64(1, "ns"))
    paths = []
    for k in range(3):
        path = root / f"m{k}_{name}"
        shutil.copy(fetch(name), path)
        with h5py.File(path, "a") as h5:
            for edit in (*SHIFTS.get(name, ()), *edits, *(last if k == 2 else ())):
                edit(h5, ns * k)
            _marked(h5, k)
        paths.append(path)
    folders = {}
    for lib in ("dascore", "again", "dasrust"):
        folders[lib] = root / lib
        folders[lib].mkdir()
        for path in paths:
            (folders[lib] / path.name).hardlink_to(path)
    times = [dascore.scan(p)[0].coords["time"] for p in paths]
    distance = scanned.coords["distance"]
    return Members(
        name,
        folders,
        [t.min for t in times],
        [t.max for t in times],
        (distance.min, distance.max),
        (-1.0, 0.0) if "fbe" in name else None,
    )


@pytest.fixture(scope="module", params=sorted(SHIFTS))
def members(request, tmp_path_factory):
    """Three members of a native format made from their rows."""
    root = tmp_path_factory.mktemp(request.param.replace(".", "_"))
    return _write_members(root, request.param)


def _query(members: Members, trim: str) -> dict:
    """The selection a trim names, from where the members lie."""
    s, e = members.starts, members.ends
    span = e[0] - s[0]
    lo, hi = members.distance
    along = {
        # both ends inside a member
        "time": (s[0] + span * 0.3, s[2] + span * 0.6),
        # every member cut along distance alone
        "distance": None,
        "both": (s[0] + span * 0.3, s[2] + span * 0.6),
        # one member cut, the next whole
        "one cut": (s[1] + span * 0.5, e[2]),
        # one member whole from its first label, the next cut to its first
        "edge": (s[1], s[2]),
    }[trim]
    query = {} if along is None else {"time": along}
    if trim in ("distance", "both"):
        query["distance"] = (lo + (hi - lo) * 0.2, lo + (hi - lo) * 0.7)
    return query


# The index a folder has for reads with native readers off.
OFF = ".off.sqlite3"


def _indexed(folder):
    """Index a folder for dasrust, and for its reads with native readers off:
    an index is built again where it is opened under the other setting.
    """
    dasrust.spool(folder).update(progress=None)
    with dasrust.native_readers(False):
        dasrust.spool(folder, index=folder / OFF).update(progress=None)


def _spool(dc, members: Members, folder: str, **index) -> "dascore.BaseSpool":
    """A library's spool of one folder of the members, indexed."""
    spool = dc.spool(members.folders[folder], **index)
    if dc is dascore:
        spool = spool.update(progress=None)
    if members.band is not None:
        spool = spool.select(start_frequency=members.band)
    return spool


def _merged(query: dict):
    """The view `query` selects, merged along time."""
    return lambda spool: list(spool.select(**query).chunk(time=None))


def _refused(*args, **kwargs):
    raise AssertionError("a member was read through dascore")


def _natively(monkeypatch):
    """Refuse every read through dascore's resolver or reader."""
    monkeypatch.setattr(FileResolver, "resolve", _refused)
    monkeypatch.setattr(FiberIO, "read", _refused)


def _compared(members, monkeypatch, view):
    """DASRust's outputs of a view, reading nothing through dascore, against
    its outputs of dascore's reads of the same files (ids exactly) and
    dascore's of its own copies (ids pairing, as their paths name them).
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _indexed(members.folders["dasrust"])
        theirs, again = (_spool(dascore, members, x) for x in ("dascore", "again"))
    theirs, again = run(view, theirs), run(view, again)
    with dasrust.native_readers(False):
        off = members.folders["dasrust"] / OFF
        expected = run(view, _spool(dasrust, members, "dasrust", index=off))
    _natively(monkeypatch)
    actual = run(view, _spool(dasrust, members, "dasrust"))
    assert theirs.error is None and len(theirs.value) == 1
    assert_same(expected, actual)
    assert_same(theirs, actual, lambda: again)


class TestFromRows:
    """Members cut by a view, merged from their rows as dascore's merge of
    them loaded gives.
    """

    @pytest.mark.parametrize("trim", ["time", "distance", "both", "one cut", "edge"])
    def test_as_dascore_merges(self, members, monkeypatch, trim):
        """Each trim of each format, equal to dascore's merge."""
        _compared(members, monkeypatch, _merged(_query(members, trim)))

    def test_no_member_made(self, members, monkeypatch):
        """Once the members' run is learned, none of them is made as a patch,
        so none is selected as the view's selections are applied to it; but
        ODH4's, whose channels ride distance, which no row rebuilds
        (`associated_coord_names`).
        """
        view = _merged(_query(members, "both"))
        dasrust.spool(members.folders["dasrust"]).update(progress=None)
        spool = _spool(dasrust, members, "dasrust")
        view(spool)
        selected = []
        select = dasrust.Patch.select

        def counted(self, *args, **kwargs):
            selected.append(kwargs)
            return select(self, *args, **kwargs)

        monkeypatch.setattr(dasrust.Patch, "select", counted)
        (merged,) = view(spool)
        assert bool(selected) == (members.name == "optasense_odh4_1.h5")
        assert merged.attrs.data_id


def _later_patch(k: int) -> dascore.Patch:
    """The example patch moved k of its own lengths along time."""
    patch = dascore.get_example_patch()
    time = patch.get_coord("time")
    length = time.max() - time.min() + time.step
    return patch.update_coords(time_min=time.min() + k * length)


class TestLoaded:
    """Merges the rows cannot make, of members loaded as dascore loads them."""

    def test_dasdae(self, tmp_path, monkeypatch):
        """DASDAE members, whose reads state what their rows cannot."""
        folders = {x: tmp_path / x for x in ("dascore", "again", "dasrust")}
        for folder in folders.values():
            folder.mkdir()
            for k in range(3):
                dascore.write(_later_patch(k), folder / f"p{k}.h5", "DASDAE")
        times = [_later_patch(k).get_coord("time") for k in range(3)]
        starts, ends = [t.min() for t in times], [t.max() for t in times]
        members = Members("dasdae", folders, starts, ends, (0, 300))
        _compared(members, monkeypatch, _merged(_query(members, "both")))

    def test_ids_off(self, tmp_path, monkeypatch):
        """Members merged without ids."""
        members = _write_members(tmp_path, PRODML)
        with dascore.config_context(patch_provenance="disabled"):
            _compared(members, monkeypatch, _merged(_query(members, "time")))

    def test_sample_selection(self, tmp_path, monkeypatch):
        """Members cut by a selection in samples, which resolves against each
        loaded member.
        """
        members = _write_members(tmp_path, PRODML)

        def view(spool):
            return list(spool.select(distance=(10, -10), samples=True).chunk(time=None))

        _compared(members, monkeypatch, view)

    @pytest.mark.filterwarnings("ignore:Dropping gauge_length:UserWarning")
    def test_first_member_warned(self, tmp_path, monkeypatch):
        """Members whose run's first read warned, each read from its file."""

        def bogus(h5, ns):
            h5["Acquisition"].attrs["GaugeLength.uom"] = "bogus"

        members = _write_members(tmp_path, PRODML, edits=(bogus,))
        _compared(members, monkeypatch, _merged(_query(members, "time")))

    def test_another_key(self, tmp_path, monkeypatch):
        """A member whose file keys its patch otherwise, so its run's key
        hashed with its place does not give its row's ids.
        """

        def moved(h5, ns):
            h5.move(RAW, "Acquisition/Raw[1]")

        members = _write_members(tmp_path, PRODML, last=(moved,))
        _compared(members, monkeypatch, _merged(_query(members, "time")))

    def test_moved_folder(self, tmp_path, monkeypatch):
        """Members whose folder moved after it was indexed, so their places
        no longer hash to their rows' ids.
        """
        members = _write_members(tmp_path, PRODML)
        _indexed(members.folders["dasrust"])
        moved = members.folders["dasrust"].rename(tmp_path / "moved")
        members.folders["dasrust"] = moved
        _compared(members, monkeypatch, _merged(_query(members, "time")))

    def test_changed_file(self, tmp_path, monkeypatch):
        """A member's file rewritten after it was indexed and the next one's
        removed: the output fails at the member the patch route meets first,
        and iteration skips it.
        """
        members = _write_members(tmp_path, PRODML)
        _indexed(members.folders["dasrust"])
        first, second = sorted(members.folders["dasrust"].glob("*.h5"))[:2]
        with h5py.File(first, "a") as h5:
            day = 86_400 * 1_000_000_000
            for edit in SHIFTS[PRODML][1:]:
                edit(h5, day)
        second.unlink()
        view = _merged({"distance": (0, 100)})
        with dasrust.native_readers(False):
            off = members.folders["dasrust"] / OFF
            expected = run(view, _spool(dasrust, members, "dasrust", index=off))
        actual = run(view, _spool(dasrust, members, "dasrust"))
        assert expected.error is None and "Skipping patch" in expected.warnings[0][1]
        assert_same(expected, actual)
