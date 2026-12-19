"""
The io area review's findings (`.scratch/review-astra-1/io.md`, R2c), each a
case that failed before its fix.
"""

import os
import subprocess
import sys
from pathlib import Path

import dascore
import h5py
import numpy as np
import pytest
from dascore.io.optodas.core import OptoDASPatchAttrs
from dascore.utils.downloader import fetch

import dasrust
from boundary import both
from dasrust import _engine
from h5edits import edited, set_attr

# A Febus file's format, run apart under a hash seed: it turns on the order
# a set of its sources iterates in, which these two seeds give both ways.
SEEDS = (0, 3)
FORMAT = """
import sys
sys.path.insert(0, sys.argv[2])
from boundary import both
outcome = both(lambda dc: dc.get_format(sys.argv[1]))
print(outcome.value, type(outcome.error).__name__)
"""


def _vax(h5):
    """The data stored as VAX-ordered floats of their size."""
    data = h5["data"][()]
    attrs = dict(h5["data"].attrs)
    del h5["data"]
    kind = {4: h5py.h5t.IEEE_F32LE, 8: h5py.h5t.IEEE_F64LE}[data.dtype.itemsize].copy()
    kind.set_order(h5py.h5t.ORDER_VAX)
    made = h5py.h5d.create(h5.id, b"data", kind, h5py.h5s.create_simple(data.shape))
    made.write(h5py.h5s.ALL, h5py.h5s.ALL, np.ascontiguousarray(data))
    h5["data"].attrs.update(attrs)


def _float_times(h5):
    """A version 1 time node holding float64 ones, flagged as times."""
    group = h5["waveforms"][next(iter(h5["waveforms"]))]
    stored = group["_coord_time"]
    attrs = {**stored.attrs, "step": np.int64(1)}
    count = stored.shape[0]
    del group["_coord_time"]
    group.create_dataset("_coord_time", data=np.ones(count)).attrs.update(attrs)


def _mixed_versions(h5):
    """A second source of the first, its version stated empty."""
    inst = h5[next(iter(h5))]
    first = next(n for n in inst if n.startswith("Source"))
    twin = inst.create_group("SourceZ")
    twin.attrs.update(dict(inst[first].attrs))
    twin.attrs["Version"] = ""


class TestReaders:
    """The io area's findings in the readers."""

    def test_a_zone_offset_in_other_digits(self, tmp_path):
        """A start time's offset in non-ASCII digits is dascore's to refuse."""
        start = set_attr("DAS", "PartStartTime", "2020-01-01T00:00:00+१a")
        path = edited(tmp_path, "prodml_flat_1.h5", start)
        both(lambda dc: dc.read(path))
        both(lambda dc: dc.scan(path))

    def test_an_interrupted_validation_is_raised(self, monkeypatch):
        """Ctrl+C while a file's attrs validate stops the read, as in dascore."""
        path = fetch("opto_das_1.hdf5")
        validate = OptoDASPatchAttrs.from_dict.__func__
        for dc in (dascore, dasrust):
            calls = []

            def interrupted(cls, *args, calls=calls, **kwargs):
                calls.append(None)
                if len(calls) == 1:
                    raise KeyboardInterrupt
                return validate(cls, *args, **kwargs)

            made = classmethod(interrupted)
            monkeypatch.setattr(OptoDASPatchAttrs, "from_dict", made)
            with pytest.raises(KeyboardInterrupt):
                dc.read(path)

    def test_an_interrupted_units_parse_is_raised(self, monkeypatch):
        """Ctrl+C while a file's units parse stops the read, as in dascore
        (the counterpart review); with the units core off, so the units
        parse in Python.
        """
        path = fetch("opto_das_1.hdf5")
        parse = dascore.units._str_to_quant
        _engine.units_core("disable")
        try:
            for dc in (dascore, dasrust):
                calls = []

                def interrupted(*args, calls=calls, **kwargs):
                    calls.append(None)
                    if len(calls) == 1:
                        raise KeyboardInterrupt
                    return parse(*args, **kwargs)

                monkeypatch.setattr(dascore.units, "_str_to_quant", interrupted)
                with pytest.raises(KeyboardInterrupt):
                    dc.read(path)
        finally:
            _engine.units_core("enable")

    def test_vax_ordered_floats_are_dascores(self, tmp_path):
        """Data in VAX byte order are dascore's to read."""
        path = edited(tmp_path, "h5_simple_2.h5", _vax)
        both(lambda dc: dc.read(path))

    def test_float_times_are_their_bits(self, tmp_path):
        """Floats flagged as times start where numpy views their bits."""
        path = tmp_path / "float_times.h5"
        dascore.write(dascore.get_example_patch(), path, "DASDAE", file_version="1")
        with h5py.File(path, "a") as h5:
            _float_times(h5)
        both(lambda dc: dc.read(path))

    def test_a_febus_file_of_mixed_versions(self, tmp_path):
        """Sources stating an empty and another version are dascore's to
        judge, under either order of them.
        """
        path = edited(tmp_path, "febus_1.h5", _mixed_versions)
        tests = str(Path(__file__).parents[1])
        found = set()
        for seed in SEEDS:
            env = {**os.environ, "PYTHONHASHSEED": str(seed)}
            args = [sys.executable, "-c", FORMAT, str(path), tests]
            done = subprocess.run(args, env=env, capture_output=True, text=True)
            assert done.returncode == 0, done.stderr
            found.add(done.stdout)
        assert len(found) == 2, found


class TestH5:
    """The io area's findings in the HDF5 helpers."""

    def test_a_window_past_the_dataset(self, tmp_path):
        """A window longer than the dataset is declined before any buffer."""
        path = tmp_path / "tiny.h5"
        with h5py.File(path, "w") as h5:
            h5["x"] = np.arange(3, dtype="uint8")
        for stop in (1 << 63, 1 << 40, 4):
            assert isinstance(_engine.h5_window(path, "x", [(0, stop)]), str)

    def test_a_group_linked_into_itself(self, tmp_path):
        """A hard link back to a group lists it there, its members once."""
        path = tmp_path / "loop.h5"
        with h5py.File(path, "w") as h5:
            h5["loop"] = h5["/"]
        dump = _engine.h5_dump(path)
        assert sorted(dump) == ["/", "/loop"]
        assert dump["/loop"]["members"] == ["loop"]
