"""
Files the Rust API writes (`crates/dasrust`), read by others.

Through the test hooks in `_engine._rust_api`: what `write_mseed` and
`write_sac` make of a patch is read by dasrust, by dascore with its own
readers, by obspy and, for miniSEED, record by record by the C library
(pymseed), and compared with what the patch holds. The refusals, the options
and the files themselves are tested in `crates/dasrust/tests/write.rs`.
"""

import importlib.util
from pathlib import Path

import dascore as dc
import numpy as np
import obspy
import pymseed
import pytest

import dasrust
from dasrust import _engine

API = _engine._rust_api
START = np.datetime64("2024-01-02T03:04:05.500", "ns")
# The second after the leap second that ended 2016.
LEAP = np.datetime64("2017-01-01", "ns").astype("int64")
CODES = ("network", "station", "location", "channel")


def _module(name):
    """A `tests/io` module, for the files it writes."""
    path = Path(__file__).parents[1] / "io" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"rust_write_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# The files those modules write, but the ones of no patch.
FILES = [_module(name) for name in ("test_mseed", "test_sac")]
MSEED, SAC = (
    {k: v for k, v in module.WRITTEN.items() if k != empty}
    for module, empty in zip(FILES, ("only_empty", "no_samples"), strict=True)
)
PUBLICATION = "mseed_publication_version"
# Those of which dascore's first patch is not dasrust's.
JOINED = FILES[0].APART
# Those of them a version does not hold: text, and in version 2 a year and
# codes past its fields, and a start whose microsecond the C library refuses;
# in SAC a code not ASCII.
REFUSED = {
    ("miniSEED", 2): {
        "v2_text",
        "v3_text",
        "year_1678",
        "after_nsterror_v3",
        "extended_ids",
    },
    ("miniSEED", 3): {"v2_text", "v3_text"},
    ("SAC", 6): {"padded_text"},
    ("SAC", 7): {"padded_text"},
}
# Those whose times it holds to a hundredth of a step: a rate of 33.3333 Hz
# and a step of a third of a second.
NEAR = {
    ("miniSEED", 2): {"uneven_rate"},
    ("SAC", 6): {"v7_big", "v7_little"},
}


def samples(dtype, count=3_000):
    """A random walk of counts, or the same as floats of a fraction."""
    walk = np.cumsum(np.random.default_rng(0).integers(-900, 900, count))
    if np.dtype(dtype).kind == "f":
        return (walk / 7).astype(dtype)
    return walk.astype(dtype)


def traces(data, stations=("STA",), start=START, step=np.timedelta64(10, "ms")):
    """A `(channel, time)` patch of traces at stations, its codes text."""
    data = np.atleast_2d(data)
    coords = {
        "seed_id": np.array([f"XX.{station}.00.HHZ" for station in stations]),
        "time": dc.get_coord(start=start, step=step, shape=(data.shape[1],)),
        "network": ("seed_id", np.array(["XX"] * len(stations))),
        "station": ("seed_id", np.array(stations)),
        "location": ("seed_id", np.array(["00"] * len(stations))),
        "channel": ("seed_id", np.array(["HHZ"] * len(stations))),
    }
    return dasrust.Patch(data=data, coords=coords, dims=("seed_id", "time"))


def same(read, wrote, dtype=None, near=False):
    """A patch read is the one written: samples, times, or where `near` those
    to a hundredth of a step, and codes.
    """
    data = np.asarray(wrote.data).astype(dtype or wrote.data.dtype)
    assert read.data.dtype == data.dtype
    np.testing.assert_array_equal(read.data, data)
    times = [p.coords.get_array("time") for p in (read, wrote)]
    if near:
        assert np.abs(times[0] - times[1]).max() <= wrote.coords.step("time") / 100
    else:
        np.testing.assert_array_equal(*times)
    for name in CODES:
        codes = [p.coords.get_array(name).tolist() for p in (read, wrote)]
        assert codes[0] == codes[1]


def refused(write, source, path, name, version, case):
    """Write a file's first patch to `path`; whether it is refused, as
    `REFUSED` has it, with no file left.
    """
    if case not in REFUSED[name, version]:
        write(source, path, version=version)
        return False
    with pytest.raises(ValueError, match=f"^Not written as {name} {version}: "):
        write(source, path, version=version)
    assert [p.name for p in path.parent.iterdir()] == [source.name]
    return True


def readers(path):
    """The one patch of a file, as dasrust and as dascore read it."""
    read = [lib.read(path) for lib in (dasrust, dc)]
    assert [len(spool) for spool in read] == [1, 1]
    return [spool[0] for spool in read]


class TestMseed:
    """miniSEED files."""

    @pytest.mark.parametrize("version", [2, 3])
    @pytest.mark.parametrize("dtype", ["int32", "float32", "float64"])
    def test_read_back(self, tmp_path, version, dtype):
        """The patch written is what dasrust and dascore read."""
        path = tmp_path / "out.mseed"
        data = np.stack([samples(dtype), -samples(dtype)])
        patch = traces(data, ("STA", "STB"))
        API.write_mseed(patch, path, version=version)
        for read in readers(path):
            same(read, patch)

    @pytest.mark.parametrize("version", [2, 3])
    def test_records(self, tmp_path, version):
        """The C library reads each record as the patch labels it."""
        path = tmp_path / "out.mseed"
        start = np.datetime64("2016-12-31T23:59:50", "ns")
        patch = traces(samples("int32", 9_000), start=start)
        API.write_mseed(
            patch, path, version=version, record_length=512, publication_version=3
        )
        times, at = patch.coords.get_array("time").astype("int64"), 0
        for record in pymseed.MS3Record.from_file(str(path), unpack_data=True):
            assert record.sourceid == "FDSN:XX_STA_00_H_H_Z"
            assert (record.formatversion, record.pubversion) == (version, 3)
            assert (record.starttime, record.samprate) == (times[at], 100.0)
            ends = at + record.numsamples
            np.testing.assert_array_equal(record.np_datasamples, patch.data[0, at:ends])
            # the library counts the leap second a record runs through
            leap = int(times[at] < LEAP <= times[ends - 1])
            assert record.endtime == times[ends - 1] - leap * 10**9
            assert record.reclen <= 512
            at = ends
        assert at == len(times)

    @pytest.mark.parametrize("dtype", ["int32", "float32", "float64"])
    def test_obspy(self, tmp_path, dtype):
        """Version 2, the default, is one obspy trace a channel."""
        path = tmp_path / "out.mseed"
        data = np.stack([samples(dtype), -samples(dtype)])
        API.write_mseed(traces(data, ("STA", "STB")), path)
        stream = obspy.read(str(path))
        assert [t.id for t in stream] == ["XX.STA.00.HHZ", "XX.STB.00.HHZ"]
        for trace, row in zip(stream, data, strict=True):
            assert trace.data.dtype == dtype
            np.testing.assert_array_equal(trace.data, row)
            assert trace.stats.starttime.ns == START.astype("int64")
            assert trace.stats.sampling_rate == 100.0
            # the publication version no patch states
            assert trace.stats.mseed.dataquality == "D"

    def test_obspy_counts_a_drifting_clock(self, tmp_path):
        """Records that each state their samples' times to a hundredth of a step
        are joined by obspy, which counts the times by the rate stated, as it
        does a recorder's.
        """
        path = tmp_path / "out.mseed"
        step = np.timedelta64(9_999_991, "ns")
        data = np.zeros(600_000, "int32")
        patch = traces(data, step=step)
        API.write_mseed(patch, path)
        (trace,) = obspy.read(str(path))
        assert (trace.stats.npts, trace.stats.sampling_rate) == (data.size, 100.0)
        last = START + (data.size - 1) * step
        off = trace.stats.endtime.ns - last.astype("int64")
        assert 0.5 < off / step.astype("int64") < 0.6
        # it is off by more than a fifth, so the step is fitted to the end
        times = dasrust.read(path)[0].get_array("time")
        off = times - patch.get_array("time")
        assert np.abs(off).max() <= step / 100

    @pytest.mark.filterwarnings("ignore::UserWarning")
    def test_obspy_reads_no_version_three(self, tmp_path):
        """What the docs say of obspy 1.5.2."""
        path = tmp_path / "out.mseed"
        API.write_mseed(traces(samples("int32")), path, version=3)
        with pytest.raises(TypeError, match="Unknown format"):
            obspy.read(str(path))
        with pytest.raises(Exception, match="julday out of bounds"):
            obspy.read(str(path), format="MSEED")

    def test_blank_codes(self, tmp_path):
        """A blank network is written, and read under any name; dascore's
        detection of version 2 asks for one, so it reads it when told the
        format.
        """
        path = tmp_path / "out.mseed"
        patch = traces(samples("int32")).update_coords(network=("seed_id", [""]))
        API.write_mseed(patch, path)
        assert obspy.read(str(path))[0].id == ".STA.00.HHZ"
        same(dc.read(path, file_format="MSEED", file_version="2")[0], patch)
        same(dasrust.read(path)[0], patch)
        named = tmp_path / "named"
        path.rename(named)
        assert API.get_format(named) == ("MSEED", "2")
        assert [read["shape"] for read in API.read(named)] == [patch.shape]
        API.write_mseed(patch, path, version=3)
        for read in readers(path):
            same(read, patch)

    @pytest.mark.parametrize("version", [2, 3])
    def test_lower_case(self, tmp_path, version):
        """Codes in lower case are written, and read under any name; dascore's
        detection of version 2 asks for upper case, so it reads them when told
        the format.
        """
        path = tmp_path / "out"
        codes = {"network": "xx", "station": "sta1", "channel": "hhz"}
        coords = {name: ("seed_id", [code]) for name, code in codes.items()}
        patch = traces(samples("int32")).update_coords(**coords)
        API.write_mseed(patch, path, version=version)
        if version == 2:
            assert obspy.read(str(path))[0].id == "xx.sta1.00.hhz"
        assert API.get_format(path) == ("MSEED", str(version))
        assert [read["shape"] for read in API.read(path)] == [patch.shape]
        same(dasrust.read(path)[0], patch)
        told = dc.read(path, file_format="MSEED", file_version=str(version))
        same(told[0], patch)

    @pytest.mark.parametrize("version", [2, 3])
    @pytest.mark.parametrize("case", MSEED)
    def test_rewritten(self, tmp_path, case, version):
        """The first patch of every file `test_mseed` writes, written again,
        is read as it was, or near it, or refused.
        """
        source, path = tmp_path / "in.mseed", tmp_path / "out.mseed"
        source.write_bytes(MSEED[case]())
        if refused(API.write_mseed, source, path, "miniSEED", version, case):
            return
        for read, lib in zip(readers(path), (dasrust, dc), strict=True):
            if lib is dc and case in JOINED:
                continue
            first = lib.read(source)[0]
            near = case in NEAR["miniSEED", 2] and version == 2
            same(read, first, near=near)
            if not near:
                assert read.attrs.sample_rate == first.attrs.sample_rate
            # a file states a publication version where its patch has none
            if (held := dict(first.attrs).get(PUBLICATION)) is not None:
                assert dict(read.attrs)[PUBLICATION] == held


class TestSac:
    """SAC files."""

    @pytest.mark.parametrize("version", [6, 7])
    @pytest.mark.parametrize("dtype", ["float32", "int32"])
    def test_read_back(self, tmp_path, version, dtype):
        """The patch written is what dasrust and dascore read."""
        path = tmp_path / "out.sac"
        start = START + np.timedelta64(123_456_789, "ns")
        patch = traces(samples(dtype), start=start)
        API.write_sac(patch, path, version=version)
        for read in readers(path):
            same(read, patch, "float32")

    def test_obspy(self, tmp_path):
        """Version 6, the default, is read by obspy, its header filled in."""
        path = tmp_path / "out.sac"
        data = samples("float32")
        API.write_sac(traces(data), path)
        trace = obspy.read(str(path))[0]
        assert trace.id == "XX.STA.00.HHZ"
        np.testing.assert_array_equal(trace.data, data)
        assert trace.stats.starttime.ns == START.astype("int64")
        assert trace.stats.delta == 0.01
        header = trace.stats.sac
        assert (header.depmin, header.depmax) == (data.min(), data.max())
        assert header.depmen == pytest.approx(data.mean(dtype="f8"))
        assert header.e == pytest.approx(29.99)
        assert (header.leven, header.iftype, header.iztype) == (1, 1, 9)

    @pytest.mark.parametrize("rate", [128, 512])
    def test_obspy_keeps_the_step(self, tmp_path, rate):
        """A step off the microsecond, which obspy rounds unless told not to."""
        path = tmp_path / "out.sac"
        step = np.timedelta64(1_000_000_000 // rate, "ns")
        data = samples("float32", rate * 60)
        API.write_sac(traces(data, step=step), path)
        trace = obspy.read(str(path), round_sampling_interval=False)[0]
        last = START + (data.size - 1) * step
        assert trace.stats.delta == 1 / rate
        assert abs(trace.stats.endtime.ns - last.astype("int64")) <= 1

    def test_obspy_reads_no_version_seven(self, tmp_path):
        """What the docs say of obspy 1.5.2."""
        path = tmp_path / "out.sac"
        API.write_sac(traces(samples("float32")), path, version=7)
        with pytest.raises(Exception, match="file size are inconsistent"):
            obspy.read(str(path))

    def test_files(self, tmp_path):
        """A file a channel, named by its codes."""
        data = np.stack([samples("float32"), -samples("float32")])
        paths = API.write_sac_files(traces(data, ("STA", "STB")), tmp_path)
        assert [Path(p).name for p in paths] == [
            "XX.STA.00.HHZ.sac",
            "XX.STB.00.HHZ.sac",
        ]
        for path, row in zip(paths, data, strict=True):
            np.testing.assert_array_equal(dc.read(path)[0].data[0], row)

    @pytest.mark.parametrize("version", [6, 7])
    @pytest.mark.parametrize("case", SAC)
    def test_rewritten(self, tmp_path, case, version):
        """Every file `test_sac` writes, written again, is read as it was,
        or near it, or refused.
        """
        source, path = tmp_path / "in.sac", tmp_path / "out.sac"
        SAC[case](source)
        first = dc.read(source)[0]
        if refused(API.write_sac, source, path, "SAC", version, case):
            return
        for read in readers(path):
            same(read, first, near=case in NEAR["SAC", 6] and version == 6)
