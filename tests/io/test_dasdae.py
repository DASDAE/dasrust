"""
The native DASDAE kernel reads as dascore's reader does.

Files dascore's writer makes (every coordinate kind the writer stores, both
versions, chunked and compressed, several patches to a file) through
`read`, `scan`, `scan_to_df`, `get_format` and spools, against dascore;
each read natively (the kernel decoded the file and filled the data). The
registry's DASDAE files, all written by PyTables, and the layouts the
kernel declines go to dascore's reader whole, with dascore's results.
"""

import shutil
from fractions import Fraction
from pathlib import Path

import dascore as dc
import h5py
import numpy as np
import pytest
from dascore.utils.downloader import fetch

import dasrust
from boundary import both
from dasrust import _engine

REGISTRY = [
    "example_dasdae_event_1.h5",
    "dispersion_event.h5",
    "deformation_rate_event_1.hdf5",
    "dss_ug_mine_loose.h5",
    "dss_ug_mine_tight.h5",
    "UoU_lf_urban.hdf5",
]
T0 = "2017-09-18T00:00:02"


def _base():
    return dc.get_example_patch()


def _cases():
    """Patches of each coordinate kind and data dtype the writer stores."""
    base = _base()
    rng = np.random.default_rng(42)
    t0 = np.datetime64("2020-01-01")
    names = np.array([f"ch{i}" for i in range(300)])
    return {
        "example": base,
        "float32": base.update(data=base.data.astype("float32")),
        "int16": base.update(data=(base.data * 100).astype("int16")),
        "uint8": base.update(data=(np.abs(base.data) * 10).astype("uint8")),
        "big_endian": base.update(data=base.data.astype(">f8")),
        "float_distance": base.update_coords(distance=np.arange(300) * 0.5),
        "fractional_time": base.update_coords(
            time=dc.get_coord(start=t0, step=Fraction(1, 1024), shape=(2000,))
        ),
        "relative_time": base.update_coords(
            time=np.arange(2000) * np.timedelta64(4, "ms")
        ),
        "strided": base.update_coords(distance=np.arange(300) * 0.25).select(
            distance=(10.0, 60.0)
        ),
        "irregular_time": base.update_coords(
            time=base.get_coord("time").values
            + rng.integers(0, 3, 2000).astype("timedelta64[ns]")
        ),
        "gapped_time": base.update_coords(
            time=np.concatenate(
                [
                    base.get_coord("time").values[:1000],
                    base.get_coord("time").values[1000:] + np.timedelta64(1, "s"),
                ]
            )
        ),
        "jittered_distance": base.update_coords(
            distance=np.arange(300) * 0.5 + rng.normal(0, 1e-9, 300)
        ),
        "noisy_distance": base.update_coords(
            distance=np.arange(300) * 0.5 + rng.normal(0, 0.2, 300)
        ),
        "float32_distance": base.update_coords(
            distance=(np.arange(300) * 0.1).astype("float32")
        ),
        "int_labels": base.update_coords(
            distance=np.arange(300) * 3 + rng.integers(0, 2, 300)
        ),
        "string_coord": base.update_coords(channel=("distance", names)),
        "float_coord": base.update_coords(lat=("distance", np.linspace(10, 11, 300))),
        "extra_attrs": base.update_attrs(foo=1, bar="x", baz=1.5, flag=True),
        "history": base.pass_filter(time=(None, 10)),
        "time_attr": base.update_attrs(event=np.datetime64("2020-01-01")),
    }


CASES = _cases()
# Every case reads natively.
SNAPPED: set[str] = set()
# Version 1 stores no fractional step.
V1_REFUSES = {"fractional_time"}


def _write(tmp_path, name, version, **kwargs):
    path = tmp_path / f"{name}_v{version}.h5"
    dc.write(CASES[name], path, "DASDAE", file_version=version, **kwargs)
    return path


def _native(call):
    """Run call, returning how many files the kernel decoded and how many
    windows native kernels read meanwhile.
    """
    before = _engine.native_counts()
    call()
    after = _engine.native_counts()
    return after[0] - before[0], after[1] - before[1]


def _read_natively(call, snapped=False):
    """A read equal to dascore's, decoded and filled natively where it reads
    anything and its labels are not snapped.
    """
    found = []
    decoded, read = _native(lambda: found.append(both(call)))
    assert decoded or snapped
    if found[0].error is None:
        assert read or snapped or not any(p.data.size for p in found[0].value)


def _reads(path):
    """The reads compared: whole, by time, by distance, by samples,
    relative, unsnapped.
    """
    return [
        lambda dc: dc.read(path),
        lambda dc: dc.read(path, time=(None, T0)),
        lambda dc: dc.read(path, distance=(10, 100)),
        lambda dc: dc.read(path, time=(10, 500), samples=True),
        lambda dc: dc.read(path, time=(1, 3), relative=True),
        lambda dc: dc.read(path, snap=False),
    ]


class TestWritten:
    """Files dascore's writer makes, read natively as dascore reads them."""

    @pytest.mark.parametrize("version", ["1", "2"])
    @pytest.mark.parametrize("name", sorted(CASES))
    def test_read(self, tmp_path, name, version):
        """Every read form equals dascore's, the kernel reading it."""
        if version == "1" and name in V1_REFUSES:
            pytest.skip("version 1 stores no fractional step")
        path = _write(tmp_path, name, version)
        for call in _reads(path):
            _read_natively(call, name in SNAPPED)
        _read_natively(lambda dc: dc.read(path, snap=False))

    @pytest.mark.parametrize("version", ["1", "2"])
    @pytest.mark.parametrize("name", sorted(CASES))
    def test_scan(self, tmp_path, name, version):
        """Summaries and frames equal dascore's, the kernel decoding them."""
        if version == "1" and name in V1_REFUSES:
            pytest.skip("version 1 stores no fractional step")
        path = _write(tmp_path, name, version)
        decoded, _ = _native(lambda: both(lambda dc: dc.scan(path)))
        assert decoded or name in SNAPPED, name
        both(lambda dc: dc.scan_to_df(path))
        both(lambda dc: dc.scan(path, snap=False))
        both(lambda dc: dc.get_format(path))

    def test_compressed(self, tmp_path):
        """Chunked, deflated and shuffled data read natively."""
        encoding = {
            "data": {"zlib": True, "complevel": 4, "shuffle": True},
        }
        path = tmp_path / "gzip.h5"
        patch = CASES["example"]
        dc.write(patch, path, "DASDAE", encoding={**encoding})
        with h5py.File(path) as h5:
            group = h5["waveforms"][next(iter(h5["waveforms"]))]
            assert group["data"].compression == "gzip"
        for call in _reads(path):
            _read_natively(call)

    def test_chunked(self, tmp_path):
        """Data in chunks of whole rows and of partial rows read natively."""
        for chunks in [(50, 2000), (64, 256)]:
            path = tmp_path / f"chunks{chunks[1]}.h5"
            encoding = {"data": {"chunksizes": chunks}}
            dc.write(CASES["float32"], path, "DASDAE", encoding=encoding)
            for call in _reads(path):
                _read_natively(call)

    def test_no_samples(self, tmp_path):
        """A patch of no samples reads as an empty array."""
        path = tmp_path / "none.h5"
        patch = CASES["example"].select(time=(0, 0), samples=True)
        dc.write(patch, path, "DASDAE")
        _read_natively(lambda dc: dc.read(path))
        both(lambda dc: list(dc.spool(path)))

    def test_many_patches(self, tmp_path):
        """A file of several patches: whole, by key, by time, and scanned."""
        base = CASES["example"]
        patches = [base, base.update_attrs(tag="b"), CASES["float_distance"]]
        path = tmp_path / "many.h5"
        dc.write(dc.spool(patches), path, "DASDAE")
        keys = [x.source_patch_key for x in dc.scan(path)]
        assert len(keys) == 3
        for call in [
            lambda dc: dc.read(path),
            lambda dc: dc.read(path, source_patch_key=keys[1]),
            lambda dc: dc.read(path, source_patch_key=keys[1:]),
            lambda dc: dc.read(path, tag="b"),
            lambda dc: dc.read(path, time=(None, T0)),
            lambda dc: dc.scan(path),
            lambda dc: dc.scan_to_df(path),
        ]:
            decoded, _ = _native(lambda: both(call))
            assert decoded

    def test_directory_scan(self, tmp_path):
        """A directory of written files, scanned as dascore scans it."""
        for name in ["example", "float32", "string_coord", "irregular_time"]:
            _write(tmp_path, name, "2")
        (tmp_path / "junk.txt").write_text("not data")
        both(lambda dc: dc.scan(tmp_path))
        both(lambda dc: dc.scan_to_df(tmp_path))
        both(lambda dc: dc.scan(tmp_path, ext=".h5"))

    def test_spool_rows(self, tmp_path):
        """A file's spool is indexed natively, and its rows are read
        natively, lazily, and filled natively.
        """
        path = _write(tmp_path, "example", "2")
        assert _native(lambda: dasrust.spool(path)) == (1, 0)
        spool = dasrust.spool(path)
        assert _native(lambda: spool[0]) == (1, 0)
        assert _native(lambda: dasrust.spool(tmp_path).update(progress=None)[0]) == (
            2,
            0,
        )
        both(lambda dc: dc.spool(path).get_contents())
        _, read = _native(lambda: both(lambda dc: dc.spool(path)[0]))
        assert read
        selected = lambda dc: dc.spool(path).select(time=(None, T0))[0]  # noqa: E731
        _, read = _native(lambda: both(selected))
        assert read

    @pytest.mark.parametrize("native", [True, False])
    def test_big_endian_rows(self, tmp_path, native):
        """Spools of big-endian data read as dascore's, either reader."""
        path = _write(tmp_path, "big_endian", "2")
        with dasrust.native_readers(native):
            both(lambda dc: dc.spool(path)[0])
            both(lambda dc: dc.spool(tmp_path).update(progress=None)[0])


class TestIngest:
    """A directory of written files, indexed fresh by each library: equal
    contents and patches, its DASDAE files made into records natively.
    """

    NAMES = ("example", "float32", "string_coord", "irregular_time", "history")

    def test_directory(self, tmp_path):
        """Hive folders of written files, a junk file among them."""
        source = tmp_path / "source"
        for i, name in enumerate(self.NAMES):
            folder = source / f"station={i % 2}"
            folder.mkdir(parents=True, exist_ok=True)
            dc.write(CASES[name], folder / f"{name}.h5", "DASDAE")
        (source / "junk.txt").write_text("not data")
        paths = {
            lib: shutil.copytree(source, tmp_path / lib)
            for lib in ("dascore", "dasrust")
        }

        def seen(dc):
            spool = dc.spool(paths[dc.__name__]).update(progress=None)
            rows, patches = spool.get_contents(), list(spool)
            # a row is found by the id its loaded patch has, not its file's
            ids = [p.attrs.data_id for p in patches]
            assert set(ids) == set(rows["data_id"])
            found = [len(spool.select(data_id=i)) for i in ids]
            assert found == [1] * len(ids)
            return len(spool), rows, patches

        decoded, read = _native(lambda: both(seen))
        assert decoded >= len(self.NAMES)
        assert read

    def test_attrs_validated_together(self, tmp_path, monkeypatch):
        """Attrs validated a class at a time: one file's attrs that do not
        validate are dascore's to scan and report, one's that warn warn, and
        every other file is made natively.
        """
        source = tmp_path / "source"
        source.mkdir()
        for name in self.NAMES:
            dc.write(CASES[name], source / f"{name}.h5", "DASDAE")
        _edit(
            source / "float32.h5",
            lambda h5, g: g.attrs.__setitem__("_attrs_acquisition_key", "bad key"),
        )
        _edit(
            source / "history.h5",
            lambda h5, g: g.attrs.__setitem__("_attrs_extra", np.array([1, 2])),
        )

        def seen(dc):
            # each library's run in the same folder, as the warnings name it
            work = tmp_path / "work"
            shutil.rmtree(work, ignore_errors=True)
            spool = dc.spool(shutil.copytree(source, work)).update(progress=None)
            return len(spool), spool.get_contents()

        decoded, _ = _native(lambda: both(seen))
        assert decoded >= len(self.NAMES)
        scanned, real = [], dc.io.core._scan_candidates

        def spy(path, *args, **kwargs):
            scanned.extend(Path(x).name for x in path)
            return real(path, *args, **kwargs)

        monkeypatch.setattr(dc.io.core, "_scan_candidates", spy)
        seen(dasrust)
        assert scanned == ["float32.h5"]


class TestRegistry:
    """The registry's DASDAE files, legacy ones dascore's reader reads."""

    @pytest.mark.parametrize("name", REGISTRY)
    def test_parity(self, name):
        """Format, summaries, frames and patches equal dascore's; the
        kernel declines the legacy groups.
        """
        path = fetch(name)
        with dc.config_context(allow_dasdae_format_unpickle=True):
            decoded, _ = _native(
                lambda: [
                    both(lambda dc: dc.get_format(path)),
                    both(lambda dc: dc.scan(path)),
                    both(lambda dc: dc.scan_to_df(path)),
                    both(lambda dc: dc.read(path)),
                    both(lambda dc: dc.read(path, time=(None, None))),
                ]
            )
        assert decoded == 0


def _edit(path, edit):
    with h5py.File(path, "a") as h5:
        group = h5["waveforms"][next(iter(h5["waveforms"]))]
        edit(h5, group)
    return path


# Edits of a written file the kernel declines.
EDITS = {
    "legacy": lambda h5, g: (
        h5.attrs.__delitem__("__attrs_coords_separate__"),
        g.attrs.__delitem__("__attrs_coords_separate__"),
    ),
    "float16_attr": lambda h5, g: g.attrs.__setitem__("_attrs_tag", np.float16(1.5)),
    "compound_attr": lambda h5, g: g.attrs.__setitem__(
        "_attrs_tag", np.array([(1, 2.0)], dtype=[("a", "i4"), ("b", "f8")])
    ),
    "empty_attr": lambda h5, g: g.attrs.__setitem__("_attrs_tag", h5py.Empty("f")),
    "dataset_in_waveforms": lambda h5, g: h5["waveforms"].create_dataset(
        "loose", data=[1]
    ),
    "group_named_like_a_node": lambda h5, g: g.create_group("_coord_x"),
    "undeclared_node": lambda h5, g: g.create_dataset("_coord_x", data=[1, 2]),
    "odd_cdims": lambda h5, g: g.attrs.__setitem__("_cdimsx", "distance"),
    "no_version": lambda h5, g: h5.attrs.__delitem__("__DASDAE_version__"),
    "shapes_disagree": lambda h5, g: g["_coord_distance"].attrs.__setitem__(
        "length", 299
    ),
}


class TestDeclined:
    """What the kernel declines is dascore's, with dascore's results."""

    @pytest.mark.parametrize("edit", sorted(EDITS))
    def test_edited(self, tmp_path, edit):
        """An edited file reads, scans and is detected as dascore does."""
        path = _edit(_write(tmp_path, "example", "2"), EDITS[edit])
        with dc.config_context(allow_dasdae_format_unpickle=True):
            for call in [
                lambda dc: dc.get_format(path),
                lambda dc: dc.scan(path),
                lambda dc: dc.read(path),
            ]:
                both(call)

    def test_truncated(self, tmp_path):
        """A truncated file is dascore's to report."""
        path = _write(tmp_path, "example", "2")
        data = path.read_bytes()
        path.write_bytes(data[: len(data) // 2])
        both(lambda dc: dc.scan(path))

    def test_snap_named(self, tmp_path):
        """A snap naming dims is dascore's to apply."""
        path = _write(tmp_path, "irregular_time", "2")
        decoded, _ = _native(lambda: both(lambda dc: dc.read(path, snap="time")))
        assert not decoded


class TestSwitch:
    """Native readers off."""

    def test_switch(self, tmp_path):
        """With native readers off nothing is read natively."""
        path = _write(tmp_path, "example", "2")
        with dasrust.native_readers(False):
            decoded, read = _native(
                lambda: [
                    dasrust.read(path),
                    dasrust.scan(path),
                    dasrust.spool(path)[0].data,
                    dasrust.spool(tmp_path).update(progress=None)[0].data,
                ]
            )
        assert (decoded, read) == (0, 0)
