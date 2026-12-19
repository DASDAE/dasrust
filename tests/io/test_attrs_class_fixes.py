"""The N1 review's findings, each against dascore."""

import shutil
import subprocess
import sys

import dascore as dc
import h5py
import numpy as np
from dascore.core.attrs import PatchAttrs
from dascore.io.febus.core import FebusPatchAttrs
from dascore.utils.downloader import fetch

import dasrust
from boundary import both


class Normalized(PatchAttrs):
    """Attrs whose constructor normalizes the tag."""

    @classmethod
    def from_dict(cls, attr_map):
        """The attrs, the tag normalized."""
        return super().from_dict({**dict(attr_map), "tag": "normalized"})


class Dumped(PatchAttrs):
    """Attrs whose dump restates the tag."""

    def model_dump(self, **kwargs):
        """The attrs, the tag restated."""
        return {**super().model_dump(**kwargs), "tag": "dumped"}


def _patch(attrs_class=PatchAttrs, **attrs):
    """The example patch with attrs of a class."""
    patch = dc.get_example_patch()
    made = attrs_class(**{**patch.attrs.model_dump(), **attrs})
    return dc.Patch(data=patch.data, coords=patch.coords, dims=patch.dims, attrs=made)


class TestReview:
    """Each finding: dasrust as dascore."""

    def test_finalizer_reading_again(self, tmp_path):
        """A finalizer which scans, run while the engine replaces the file it
        holds, does not wait on itself.
        """
        path = tmp_path / "example.h5"
        dc.write(dc.get_example_patch(), path, "DASDAE")
        code = (
            "import io, sys, dasrust\n"
            "path = sys.argv[1]\n"
            "class Named(io.BytesIO):\n"
            "    name = path\n"
            "    def __del__(self):\n"
            "        dasrust.scan(path, progress=None)\n"
            "data = open(path, 'rb').read()\n"
            "try:\n"
            "    dasrust.scan((Named(data) for _ in range(3)), progress=None)\n"
            "except TypeError:\n"
            "    pass  # as dascore raises\n"
            "dasrust.scan(path, progress=None)\n"
        )
        done = subprocess.run(
            [sys.executable, "-c", code, str(path)], timeout=120, capture_output=True
        )
        assert done.returncode == 0, done.stderr.decode()

    def test_classes_in_one_file(self, tmp_path):
        """A file of patches of two attrs classes, the first's not valid."""
        source = tmp_path / "source"
        source.mkdir()
        febus = _patch(FebusPatchAttrs)
        febus = febus.update_coords(time_min=febus.get_coord("time").max())
        dc.write(dc.spool([_patch(), febus]), source / "two.h5", "DASDAE")
        with h5py.File(source / "two.h5", "a") as h5:
            group = h5["waveforms"][next(iter(h5["waveforms"]))]
            group.attrs["_attrs_acquisition_key"] = "bad key"

        def seen(lib):
            work = tmp_path / "work"
            shutil.rmtree(work, ignore_errors=True)
            spool = lib.spool(shutil.copytree(source, work)).update(progress=None)
            return len(spool), spool.get_contents()

        both(seen)

    def test_max_shift_decode(self):
        """Ids of a file read under its default snap and another max_shift."""
        path = fetch("prodml_2.1.h5")
        with dc.config_context(max_shift=0.3):
            both(lambda lib: lib.spool(path).get_contents())

    def test_resource_left_to_the_reader(self, tmp_path):
        """A file a format given does not read is the reader's to open."""
        path = tmp_path / "text.txt"
        path.write_text("not data")
        both(lambda lib: lib.scan(path, file_format="DASDAE", file_version="2"))

    def test_open_handle(self, tmp_path):
        """An open file is read as it is open, not from the disk."""
        path = tmp_path / "example.h5"
        dc.write(dc.get_example_patch(), path, "DASDAE")
        handle = h5py.File(path, "r+", driver="core", backing_store=False)
        group = handle["waveforms"][next(iter(handle["waveforms"]))]
        group.attrs["_attrs_tag"] = "in memory"
        both(lambda lib: lib.read(handle)[0].attrs.tag)

    def test_constructor_of_a_class(self, tmp_path):
        """A class's own constructor makes the attrs an index holds."""
        path = tmp_path / "normalized.h5"
        dc.write(_patch(Normalized), path, "DASDAE")
        both(lambda lib: lib.spool(path).get_contents()["tag"].tolist())

    def test_dump_of_a_class(self, tmp_path):
        """A class's own dump gives the attrs a spool holds, in memory and
        in an index.
        """
        patch = _patch(Dumped)
        both(lambda lib: lib.spool([patch]).get_contents()["tag"].tolist())
        path = tmp_path / "dumped.h5"
        dc.write(patch, path, "DASDAE")
        both(lambda lib: lib.spool(path).get_contents()["tag"].tolist())

    def test_arrays(self, tmp_path):
        """Data read through the engine's loader, windows included."""
        path = tmp_path / "example.h5"
        dc.write(dc.get_example_patch(), path, "DASDAE")
        both(lambda lib: np.asarray(lib.read(path, distance=(10, 20))[0].data))
        assert isinstance(dasrust.read(path)[0], dasrust.Patch)
