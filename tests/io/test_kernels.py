"""
What every native kernel shares: the dascore constants it holds copies of
equal dascore's, and a built-in reader is read natively whatever replaces
its methods, unless native readers are off.
"""

import functools
import importlib
import subprocess
import sys

import dascore as dc
import pytest
from dascore.io.core import FiberIO
from dascore.utils.downloader import fetch

import daso3
from boundary import assert_same, run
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
    ("TDMS", "4713"): "sample_tdms_file_v4713.tdms",
    ("segy", "1.0"): "conoco_segy_1.sgy",
    ("segy", "2.1"): "small_channel_patch.sgy",
    ("APSensing", "10"): "ap_sensing_1.hdf5",
    ("NeubrexDAS", "1"): "neubrex_das_1.h5",
    ("NeubrexRFS", "1"): "neubrex_dss_forge.h5",
    ("GDR_DAS", "1"): "gdr_1.h5",
    ("ODH4", "1"): "optasense_odh4_1.h5",
    ("NokiaOFDRH5", "1"): "nokia_ofdr_downsampled_1.h5",
    ("H5Simple", "1"): "h5_simple_2.h5",
    ("DASHDF5", "1.0"): "PoroTomo_iDAS_1.h5",
}


def _value(name):
    module, _, attr = name.rpartition(".")
    return getattr(importlib.import_module(module), attr)


class TestConstants:
    """The constants the kernels copy are dascore's."""

    @pytest.mark.parametrize("name", [n for n, _ in _engine.kernel_constants()])
    def test_constant(self, name):
        """A dict's items in order (as text), or a sequence's members."""
        held = dict(_engine.kernel_constants())[name]
        stated = _value(name)
        if isinstance(stated, dict):
            assert [[str(k), str(v)] for k, v in stated.items()] == held
        elif isinstance(stated, str):
            assert [[stated]] == held
        else:
            assert sorted(stated) == sorted(x[0] for x in held)


class TestBuiltin:
    """A built-in reader is the engine's whatever replaces its methods; off the
    pin, or with native readers off, every format is dascore's.
    """

    @pytest.mark.parametrize("reader", sorted(READERS))
    def test_replaced_not_followed(self, monkeypatch, reader):
        """Methods replaced on a reader's class, stating the snap the
        originals do, are not run: the kernel reads the file as dascore's
        own methods do.
        """
        path = fetch(READERS[reader])
        expected = run(lambda: list(dc.read(path)))
        cls = type(FiberIO.manager.get_fiberio(format=reader[0], version=reader[1]))

        def replaced(original):
            @functools.wraps(original)
            def method(*args, **kwargs):
                raise AssertionError("a replaced method ran")

            return method

        for name in ("get_metadata", "read_array"):
            monkeypatch.setattr(cls, name, replaced(getattr(cls, name)))
        found = []
        decoded, read = counted(
            lambda: found.append(run(lambda: list(daso3.read(path))))
        )
        assert_same(expected, found[0])
        assert expected.error is None
        assert expected.value
        assert [type(p.attrs) for p in found[0].value] == [
            type(p.attrs) for p in expected.value
        ]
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

    def test_fresh_process(self):
        """A fresh process at the pin warns of nothing and reads natively."""
        code = (
            "import warnings\n"
            "warnings.simplefilter('error')\n"
            "import daso3\n"
            f"daso3.read({str(fetch(READERS[('Silixa_H5', '1')]))!r})\n"
            "assert all(daso3._engine.native_counts()), daso3._engine.native_counts()\n"
        )
        subprocess.run([sys.executable, "-c", code], check=True, timeout=120)
