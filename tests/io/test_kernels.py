"""
What every native kernel shares: the dascore constants it holds copies of
equal dascore's, and a reader whose methods are not dascore's own goes
through dascore, with one warning, until they are again.
"""

import contextlib
import importlib
import subprocess
import sys
import warnings

import dascore as dc
import pytest
from dascore.io.core import FiberIO
from dascore.utils.downloader import fetch

import daso3
from boundary import both
from daso3 import _engine
from parity import counted

# A file each kernel reads, by the reader standing for it.
READERS = {
    ("PRODML", "2.0"): "prodml_2.0.h5",
    ("PRODML", "2.1"): "prodml_2.1.h5",
    ("PRODML_FLAT", "1"): "prodml_flat_1.h5",
    ("febus", "1"): "valencia_febus_example.h5",
    ("febus", "2"): "febus_2.h5",
    ("febus_bsl_h5", "1"): "febusg1_C2_2026-06-03T17.18.13+0200.bsl.h5",
    ("febus_mtx_h5", "1"): "febus-g1-spectra_C2_2026-06-03T17.28.13+0200.mtx.h5",
    ("FEBUS_T1", "1"): "febus_dts.h5",
    ("TERRA15", "4"): "terra15_das_1_trimmed.hdf5",
    ("TERRA15", "5"): "terra15_v5_test_file.hdf5",
    ("TERRA15", "6"): "terra15_v6_test_file.hdf5",
    ("OptoDAS", "7"): "opto_das_v7_1.hdf5",
    ("OptoDAS", "8"): "opto_das_1.hdf5",
    ("Silixa_H5", "1"): "silixa_h5_1.hdf5",
    ("Silixa_H5", "2"): "silixa_h5_ingv_1.h5",
    ("Silixa_H5", "3"): "silixa_h5_idas2_1.h5",
}


def _value(name):
    module, _, attr = name.rpartition(".")
    return getattr(importlib.import_module(module), attr)


class TestConstants:
    """The constants the kernels copy are dascore's."""

    @pytest.mark.parametrize("name", [n for n, _ in _engine.kernel_constants()])
    def test_constant(self, name):
        """A dict's items in order, or a sequence's members."""
        held = dict(_engine.kernel_constants())[name]
        stated = _value(name)
        if isinstance(stated, dict):
            assert [list(x) for x in stated.items()] == held
        elif isinstance(stated, str):
            assert [[stated]] == held
        else:
            assert sorted(stated) == sorted(x[0] for x in held)


class TestEligible:
    """A reader whose methods are not dascore's own is dascore's to run."""

    @pytest.mark.parametrize("method", ["get_metadata", "read_array"])
    @pytest.mark.parametrize("reader", sorted(READERS))
    def test_replaced(self, monkeypatch, reader, method):
        """Replaced, the reader's files read through dascore; restored,
        natively again.
        """
        path = fetch(READERS[reader])
        # dascore caches each reader's default snap from its signature
        daso3.read(path)
        io = FiberIO.manager.get_fiberio(format=reader[0], version=reader[1])
        cls = type(io)
        original = getattr(cls, method)

        def replaced(self, *args, **kwargs):
            return original(self, *args, **kwargs)

        monkeypatch.setattr(cls, method, replaced)
        with warnings.catch_warnings(record=True), contextlib.suppress(Exception):
            warnings.simplefilter("always")
            daso3.read(path)
        decoded, read = counted(lambda: both(lambda dc: dc.read(path)))
        assert (decoded, read) == (0, 0)
        monkeypatch.undo()
        decoded, read = counted(lambda: daso3.read(path))
        assert decoded and read

    @pytest.mark.parametrize("reader", sorted(READERS))
    def test_switch(self, reader):
        """With native readers off nothing is read natively."""
        path = fetch(READERS[reader])
        with daso3.native_readers(False):
            decoded, read = counted(
                lambda: [daso3.read(path), daso3.scan(path), daso3.spool(path)[0].data]
            )
        assert (decoded, read) == (0, 0)
        assert dc.get_format(path) == reader

    def test_judged_under_future_annotations(self):
        """
        A reader first judged from code under `from __future__ import
        annotations` is still dascore's own: its module's source is compiled
        without the caller's flags.
        """
        code = (
            "from __future__ import annotations\n"
            "import warnings, daso3\n"
            "warnings.simplefilter('error')\n"
            f"daso3.read({str(fetch(READERS[('Silixa_H5', '1')]))!r})\n"
            "assert all(daso3._engine.native_counts()), daso3._engine.native_counts()\n"
        )
        subprocess.run([sys.executable, "-c", code], check=True, timeout=120)

    def test_rebound_class(self, monkeypatch):
        """
        A reader's class rebound at its name is no longer the one dascore's
        module defines, though judged before; bound again, it is.
        """
        path = fetch(READERS[("Silixa_H5", "1")])
        daso3.read(path)
        core = importlib.import_module("dascore.io.silixah5.core")
        monkeypatch.setattr(core, "SilixaH5V1", object())
        assert _engine.native_format(path, "Silixa_H5", "1") is None
        monkeypatch.undo()
        assert tuple(_engine.native_format(path, "Silixa_H5", "1")) == (
            "Silixa_H5",
            "1",
        )
