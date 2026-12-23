"""
What every native kernel shares: the dascore constants it holds copies of
equal dascore's, and a built-in reader is read natively whatever replaces
its methods, unless native readers are off.
"""

import functools
import importlib
import os
import shutil
import subprocess
import sys

import dascore as dc
import pytest
from dascore.io.core import FiberIO
from dascore.utils.downloader import fetch

import dasrust
from boundary import assert_same, run
from dasrust import _engine
from parity import counted

# A file each kernel reads, by the reader standing for it.
READERS = {
    ("PRODML", "2.0"): "prodml_2.0.h5",
    ("PRODML", "2.1"): "prodml_2.1.h5",
    ("PRODML_FLAT", "1"): "prodml_flat_1.h5",
    ("febus", "1"): "valencia_febus_example.h5",
    ("febus", "2"): "febus_1.h5",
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
    ("MSEED", "2"): "etna_9n_3chan_10s.mseed",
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


CONSTANT_PATHS = {
    "dashdf5.cf_dims": "dascore.io.dashdf5.utils._CF_DIMS",
    "dashdf5.crs_mapping": "dascore.io.dashdf5.utils._CRS_MAPPING",
    "dashdf5.das_attr_mapping": "dascore.io.dashdf5.utils._DAS_ATTR_MAPPING",
    "dashdf5.root_attr_mapping": "dascore.io.dashdf5.utils._ROOT_ATTR_MAPPING",
    "febus.g1_h5_attr_map": "dascore.io.febus.g1utils._G1_H5_ATTR_MAP",
    "febus.t1_attrs": "dascore.io.febus.t1utils._T1_ATTRS",
    "febus.t1_root_attrs": "dascore.io.febus.t1utils._T1_ROOT_ATTRS",
    "gdr.v1_attr_map": "dascore.io.gdr.utils_das._V1_ATTR_MAP",
    "h5simple.default_attrs": "dascore.io.h5simple.utils.DEFAULT_ATTRS",
    "h5simple.storage_provenance_attrs": "dascore.constants.STORAGE_PROVENANCE_ATTRS",
    "odh4.unit_map": "dascore.io.odh4.utils._UNIT_MAP",
    "prodml.custom_attrs": "dascore.io.prodml.utils._CUSTOM_ATTRS",
    "prodml.fbe_node_attrs": "dascore.io.prodml.utils._FBE_NODE_ATTRS",
    "prodml.fbe_parent_attrs": "dascore.io.prodml.utils._FBE_PARENT_ATTRS",
    "prodml.flat_dataset": "dascore.io.prodml.utils._FLAT_DATASET",
    "prodml.measure_units": "dascore.io.prodml.utils._MEASURE_UNITS",
    "prodml.root_attrs": "dascore.io.prodml.utils._ROOT_ATTRS",
    "prodml.valid_data_types": "dascore.constants.VALID_DATA_TYPES",
    "segy.sample_bytes": "dascore.io.segy.utils._SAMPLE_BYTES",
    "silixa.attr_map": "dascore.io.silixah5.utils._ATTR_MAP",
    "silixa.blankable_attrs": "dascore.io.silixah5.utils._BLANKABLE_ATTRS",
    "silixa.carina_attr_map": "dascore.io.silixah5.utils._CARINA_ATTR_MAP",
    "silixa.carina_channel_map": "dascore.io.silixah5.utils._CARINA_CHANNEL_MAP",
    "silixa.carina_data_name": "dascore.io.silixah5.utils._CARINA_DATA_NAME",
    "silixa.idas2_attr_map": "dascore.io.silixah5.utils._IDAS2_ATTR_MAP",
    "silixa.idas2_data_name": "dascore.io.silixah5.utils._IDAS2_DATA_NAME",
    "silixa.pulse_width_units": "dascore.io.silixah5.utils._PULSE_WIDTH_UNITS",
    "tdms.attr_names": "dascore.io.tdms.core._ATTR_NAMES",
}


def _value(name):
    module, _, attr = name.rpartition(".")
    return getattr(importlib.import_module(module), attr)


class TestConstants:
    """The constants the kernels copy are dascore's."""

    def test_labels(self):
        """Every kernel constant has one explicit reference comparison."""
        names = [name for name, _ in _engine.kernel_constants()]
        assert len(names) == len(set(names))
        assert set(names) == CONSTANT_PATHS.keys()

    @pytest.mark.parametrize("name", sorted(CONSTANT_PATHS))
    def test_constant(self, name):
        """A dict's items in order (as text), or a sequence's members."""
        held = dict(_engine.kernel_constants())[name]
        stated = _value(CONSTANT_PATHS[name])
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
            lambda: found.append(run(lambda: list(dasrust.read(path))))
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
        with dasrust.native_readers(False):
            decoded, read = counted(
                lambda: [
                    dasrust.read(path),
                    dasrust.scan(path),
                    dasrust.spool(path)[0].data,
                ]
            )
        assert (decoded, read) == (0, 0)
        assert dc.get_format(path) == reader

    def test_fresh_process(self):
        """A fresh process at the pin warns of nothing and reads natively."""
        code = (
            "import warnings\n"
            "warnings.simplefilter('error')\n"
            "import dasrust\n"
            f"dasrust.read({str(fetch(READERS[('Silixa_H5', '1')]))!r})\n"
            "assert all(dasrust._engine.native_counts()), "
            "dasrust._engine.native_counts()\n"
        )
        subprocess.run([sys.executable, "-c", code], check=True, timeout=120)


class TestIndexed:
    """Files a new index reads together."""

    @pytest.mark.parametrize("last", ["decimated_optodas.hdf5", "opto_das_1.hdf5"])
    def test_each_decoded_once(self, tmp_path, last):
        """Each file is decoded once, where one of another format stands
        between two of a format in the folder's own order, in which they are
        read.
        """
        for name in "abc":
            (tmp_path / f"{name}.h5").touch()
        names = ["opto_das_1.hdf5", "valencia_febus_example.h5", last]
        for place, name in zip(os.listdir(tmp_path), names, strict=True):
            shutil.copyfile(fetch(name), tmp_path / place)
        before = _engine.native_counts()[0]
        spool = dasrust.spool(tmp_path).update()
        assert _engine.native_counts()[0] - before == len(names)
        formats = spool.get_contents()["source_format"]
        assert sorted(formats.str.upper()) == ["FEBUS", "OPTODAS", "OPTODAS"]


class TestWindowReads:
    """Small windows preserve native reader parity on existing format fixtures."""

    @pytest.mark.parametrize(
        "reader",
        [
            ("PRODML", "2.0"),
            ("FEBUS_T1", "1"),
            ("ODH4", "1"),
            ("GDR_DAS", "1"),
            ("segy", "1.0"),
            ("H5Simple", "1"),
            ("DASHDF5", "1.0"),
            ("Silixa_H5", "3"),
            ("TDMS", "4713"),
            ("MSEED", "2"),
        ],
    )
    def test_time_window(self, reader):
        """Existing fixtures give the same data and attrs for a two-sample read."""
        path = fetch(READERS[reader])
        expected = run(lambda: list(dc.read(path, samples=True, time=(1, 3))))
        found = []
        decoded, read = counted(
            lambda: found.append(
                run(lambda: list(dasrust.read(path, samples=True, time=(1, 3))))
            )
        )
        assert expected.error is None
        assert_same(expected, found[0])
        assert decoded and read
