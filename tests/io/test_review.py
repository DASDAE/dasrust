"""The D4a review's findings, each against dascore."""

import time
from pathlib import Path

import dascore
import dascore as dc
import h5py
import numpy as np
import pytest
from dascore.core.source import ArraySource
from dascore.io.core import FiberIO
from dascore.io.silixah5.utils import _CARINA_EXPECTED_ATTRS

import daso3
from boundary import assert_same, both, run


def _save(path, values):
    coord = dc.get_coord(data=values, snap=False)
    patch = dc.Patch(data=np.arange(len(values)), coords={"x": coord}, dims=("x",))
    dc.write(patch, path, "DASDAE", file_version="2")
    return path


# The one directory the review's directory format claims, while a test runs.
_TARGET: list[Path] = []


class ReviewDirectory(FiberIO):
    """A directory format of one member, claiming only `_TARGET`."""

    name, version, input_type = "REVIEW_DIR", "1", "directory"

    def get_version(self, resource, **kwargs):
        """Claim the target directory alone."""
        return "1" if Path(str(resource)).resolve() in _TARGET else None

    def get_metadata(self, resource, *, snap=False):
        """One patch whose member is the directory's file."""
        source = ArraySource(path=str(Path(str(resource)) / "member.txt"))
        return [dc.get_example_patch().drop_data().new(source=source)]


class TestReview:
    """Each finding reads as dascore reads it."""

    def test_reduced_precision_integers(self, tmp_path):
        """An integer type of reduced precision and a bit offset is h5py's
        to convert.
        """
        path = _save(tmp_path / "offset.h5", np.arange(3))
        with h5py.File(path, "r+") as h5:
            group = next(iter(h5["waveforms"].values()))
            del group["data"]
            kind = h5py.h5t.STD_U16LE.copy()
            kind.set_precision(12)
            kind.set_offset(4)
            space = h5py.h5s.create_simple((3,))
            data = h5py.h5d.create(group.id, b"data", kind, space)
            data.write(h5py.h5s.ALL, h5py.h5s.ALL, np.array([1, 2, 3], dtype="u2"))
        both(lambda dc: dc.read(path)[0].data)

    @pytest.mark.parametrize("dtype", ["datetime64[ns]", "int64", "uint64"])
    def test_large_labels_snap_in_ticks(self, tmp_path, dtype):
        """Labels far from zero are judged in their own ticks."""
        values = np.arange(13, dtype="i8") * 100
        values[2] += 30
        if dtype == "datetime64[ns]":
            values = np.datetime64("2020-01-01", "ns") + values
        else:
            values = (values + 2**62).astype(dtype)
        path = _save(tmp_path / "jitter.h5", values)
        both(lambda dc: dc.read(path)[0].get_coord("x"))

    def test_instance_override(self, tmp_path):
        """A method set on the reader instance is dascore's to run."""
        path = _save(tmp_path / "instance.h5", np.arange(3))
        reader = FiberIO.manager.get_fiberio(format="DASDAE", version="2")
        reader.read = lambda *args, **kwargs: dc.spool([])
        try:
            assert len(daso3.read(path, "DASDAE", "2")) == 0
        finally:
            del reader.read

    def test_code_replaced(self, tmp_path):
        """A detector whose code was replaced in place is dascore's to run."""
        path = _save(tmp_path / "code.h5", np.arange(3))
        reader = FiberIO.manager.get_fiberio(format="DASDAE", version="2")
        func = type(reader).get_version.func
        original = func.__code__
        consts = tuple(
            "__missing__" if x == "__format__" else x for x in original.co_consts
        )
        func.__code__ = original.replace(co_consts=consts)
        try:
            both(lambda dc: dc.get_format(path, "DASDAE", "2"))
        finally:
            func.__code__ = original
        assert tuple(daso3.get_format(path, "DASDAE", "2")) == ("DASDAE", "2")

    def test_unknown_version_in_an_update(self, tmp_path):
        """A file of a version no reader knows is skipped as dascore skips it."""
        folder = tmp_path / "archive"
        folder.mkdir()
        with h5py.File(folder / "future.h5", "w") as h5:
            h5.attrs["__format__"] = "DASDAE"
            h5.attrs["__DASDAE_version__"] = "999"

        def update(dc):
            # each library indexes the same folder afresh
            for index in folder.glob(".dascore_index*"):
                index.unlink()
            return len(dc.spool(folder).update(progress=None))

        expected, actual = run(update, dascore), run(update, daso3)
        assert_same(expected, actual)

    def test_directory_members_by_timestamp(self, tmp_path):
        """A directory format's members older than the timestamp are left out."""
        _TARGET.append(tmp_path.resolve())
        member = tmp_path / "member.txt"
        member.write_text("x")
        kwargs = dict(
            file_format="REVIEW_DIR",
            file_version="1",
            timestamp=time.time() + 100_000,
            progress=None,
        )
        try:
            both(lambda dc: len(dc.scan(tmp_path, **kwargs)))
        finally:
            _TARGET.clear()

    def test_wide_span(self, tmp_path):
        """Labels too far apart to span are dascore's to report."""
        values = np.array([0, 2 * 10**18, 5 * 10**18], dtype="i8")
        path = _save(tmp_path / "wide.h5", values)
        both(lambda dc: dc.scan(path, progress=None))

    def test_null_channel_map(self, tmp_path):
        """A Carina channel map of a null dataspace is not one."""
        path = tmp_path / "null-map.h5"
        with h5py.File(path, "w") as h5:
            h5.create_dataset("Fiber", shape=(2, 3), dtype="f8")
            h5.create_dataset("ChannelMap", data=h5py.Empty("i4"))
            for name in _CARINA_EXPECTED_ATTRS:
                h5.attrs[name] = 0
        both(lambda dc: dc.get_format(path, "Silixa_H5", "2"))
