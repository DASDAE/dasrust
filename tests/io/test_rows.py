"""
Spool rows of the files the kernels read load natively: each row's patch
is made of the engine's metadata and a lazy array of the stored array,
with no call of dascore's resolver or reader, and equals the patch
dascore's read of the row gives (native readers off), its source included.
"""

import shutil
import warnings
from dataclasses import asdict

import dascore
import numpy as np
import pytest
from dascore.io.core import FiberIO
from dascore.io.index.catalog import FileResolver
from dascore.utils.downloader import fetch
from pydantic import ConfigDict, model_validator

import daso3
from boundary import assert_same, run
from h5edits import edited
from parity import NATIVE_FILES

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


def _rows(spool, native: bool):
    """Each row's patch and every field of its source, its byte layout
    included, read natively or by dascore.
    """
    with daso3.native_readers(native):
        return run(lambda: [(p, asdict(p._source)) for p in spool])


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
