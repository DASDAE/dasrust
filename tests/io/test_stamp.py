"""
A read's and a scan's ids and sources, stamped by dascore on the metadata
the engine read, equal dascore's own, every field of each source included.
An update's records and spool rows, the engine's to stamp, take the same
ids.
"""

import functools
import shutil
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

import dascore
import numpy as np
import pytest
from dascore.io.core import FiberIO
from dascore.utils.downloader import fetch
from pydantic import ConfigDict, model_validator

import dasrust
from boundary import Outcome, assert_same, both, run
from h5edits import edited, set_attr
from parity import NATIVE_FILES

FIBERIO = "etna_9n_3chan_10s.mseed"
NOKIA = "nokia_ofdr_downsampled_1.h5"


class WarningAttrs(dascore.PatchAttrs):
    """Attrs whose validator warns, naming the data id it validates."""

    @model_validator(mode="before")
    @classmethod
    def _watched(cls, data):
        warnings.warn(f"validated {data.get('data_id')}", UserWarning, stacklevel=2)
        return data


class IgnoringAttrs(dascore.PatchAttrs):
    """Attrs ignoring extras, so a file's stored id and snapped dims too."""

    model_config = ConfigDict(extra="ignore")


CALLS = {
    "read": lambda dc, path, key: dc.read(path),
    "read unsnapped": lambda dc, path, key: dc.read(path, snap=False),
    "read by key": lambda dc, path, key: dc.read(path, source_patch_key=key),
    "scan": lambda dc, path, key: dc.scan(path, progress=None),
    "scan unsnapped": lambda dc, path, key: dc.scan(path, snap=False, progress=None),
}


@pytest.fixture
def folder(tmp_path):
    """A file of each format a kernel reads, one of two patches keyed by
    place, DASDAE files stating their ids (one of two patches, one of attrs
    whose validator warns, one of attrs that ignore what it states), and a
    file of a reader the engine does not stand for.
    """
    for name in (*NATIVE_FILES, FIBERIO):
        (tmp_path / name).hardlink_to(fetch(name))
    step = dascore.scan(fetch(NOKIA))[0].coords["distance"].step
    spans = np.array([[0.5, 200.5], [1000.5, 1300.5]]) * step
    edited(tmp_path, NOKIA, set_attr("data", "masked", spans))
    patch = dascore.get_example_patch()
    time = patch.get_coord("time")
    later = patch.update_coords(time_min=time.max() + time.step)
    dascore.write(dascore.spool([patch, later]), tmp_path / "two.h5", "DASDAE")
    watched = patch.update(attrs=WarningAttrs(**patch.attrs.model_dump()))
    dascore.write(watched, tmp_path / "watched.h5", "DASDAE")
    ignoring = patch.update(attrs=IgnoringAttrs(**patch.attrs.model_dump()))
    dascore.write(ignoring, tmp_path / "ignoring.h5", "DASDAE")
    return tmp_path


def _refuse_reader(monkeypatch, path):
    """Make the methods of the reader of `path` raise, their signatures, and
    so the default snap, kept: a call then passes only where the engine read
    the file.
    """
    format_, version = dascore.get_format(path)
    cls = type(FiberIO.manager.get_fiberio(format=format_, version=version))
    for name in ("get_metadata", "read_array"):

        @functools.wraps(getattr(cls, name))
        def refused(*args, **kwargs):
            raise AssertionError(f"dascore's reader read {path.name}")

        monkeypatch.setattr(cls, name, refused)


def _stamped(found):
    """Each patch read with every field of its source, or each summary."""
    meta = dascore.PatchMeta
    return [(x, asdict(x._source)) if isinstance(x, meta) else x for x in found]


@pytest.mark.filterwarnings("ignore:validated:UserWarning")
class TestStamp:
    """Ids and sources as dascore stamps them."""

    @pytest.mark.parametrize(
        "config", [{}, {"max_shift": 0.3}, {"patch_provenance": "disabled"}]
    )
    @pytest.mark.parametrize("call", CALLS.values(), ids=CALLS)
    def test_as_dascore(self, folder, monkeypatch, config, call):
        """Each file read or scanned under a config, or its last patch read
        by key; the engine reads every file but that of the reader it does
        not stand for.
        """
        for path in sorted(folder.iterdir()):
            key = dascore.scan(path, progress=None)[-1].source_patch_key
            with dascore.config_context(**config), monkeypatch.context() as patched:
                expected = run(lambda: _stamped(call(dascore, path, key)))
                if path.name != FIBERIO:
                    _refuse_reader(patched, path)
                actual = run(lambda: _stamped(call(dasrust, path, key)))
            assert_same(expected, actual)

    def test_spool(self, folder):
        """The folder indexed and its rows read by each library in turn, in
        one place, as its ids name the path; but the file whose validator
        warns, which an update validates once where dascore's scan
        validates it at each step.
        """
        work = folder.parent / "work"
        skip = shutil.ignore_patterns("watched.h5")

        def seen(dc):
            shutil.rmtree(work, ignore_errors=True)
            copied = shutil.copytree(folder, work, ignore=skip)
            spool = dc.spool(copied).update(progress=None)
            return spool.get_contents(), _stamped(spool)

        contents, rows = both(seen).value
        assert len(contents) == len(rows) == 24

    def test_update_validates_once(self, folder):
        """Deviation: an update validates a file's attrs once, in its class's
        batch, where dascore's scan validates them at each step.
        """

        def validations(dc, name):
            copied = folder.parent / name
            copied.mkdir()
            shutil.copy(folder / "watched.h5", copied)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                dc.spool(copied).update(progress=None)
            return sum("validated" in str(x.message) for x in caught)

        assert validations(dasrust, "once") == 1
        assert validations(dascore, "each") > 1

    def test_threads(self, folder, monkeypatch):
        """Reads on several threads at once, switching often, each of a file
        the engine reads.
        """
        paths = [x for x in sorted(folder.iterdir()) if x.name != FIBERIO] * 3
        expected = [_stamped(dascore.read(x)) for x in paths]
        for path in set(paths):
            _refuse_reader(monkeypatch, path)
        interval = sys.getswitchinterval()
        sys.setswitchinterval(1e-6)
        try:
            with ThreadPoolExecutor(4) as pool:
                actual = list(pool.map(lambda x: _stamped(dasrust.read(x)), paths))
        finally:
            sys.setswitchinterval(interval)
        assert_same(Outcome(expected), Outcome(actual))
