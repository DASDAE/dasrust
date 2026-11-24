"""
The native PRODML kernels read as dascore's readers do.

Every PRODML and PRODML_FLAT file of the test data, files dascore's writer
makes (data dtypes, compressed and chunked), and layouts an editor made
(several raw nodes, missing times, unstated time units, disagreeing
shapes, unread values, links, creation order, units in other places, labels
off their grid), through `get_format`, `scan`, `scan_to_df`, `read` and
spools, against dascore; native where the kernel reads the file, and
dascore's results where it declines.
"""

import shutil

import dascore as dc
import h5py
import numpy as np
import pytest
from dascore.utils.downloader import fetch

from boundary import both
from parity import alike, counted, directory, reads

REGISTRY = [
    "prodml_2.0.h5",
    "prodml_2.1.h5",
    "iDAS005_hdf5_example.626.h5",
    "prodml_fbe_1.h5",
    "prodml_flat_1.h5",
]
# 69 MB of gzip: read once, not in every form
LARGE = "opta_sense_quantx_v2.h5"


def _patch():
    return dc.get_example_patch()


WRITTEN = {
    "float64": lambda p: p,
    "float32": lambda p: p.update(data=p.data.astype("float32")),
    "int16": lambda p: p.update(data=(p.data * 100).astype("int16")),
    "int32": lambda p: p.update(data=(p.data * 100).astype("int32")),
    "distance_first": lambda p: p.transpose("distance", "time"),
}


def _written(tmp_path, name, **kwargs):
    path = tmp_path / f"{name}.h5"
    dc.write(WRITTEN[name](_patch()), path, "PRODML", file_version="2.1", **kwargs)
    return path


def _copy(tmp_path, name, edit, source=None):
    """A copy of a file with `edit(h5)` applied."""
    path = tmp_path / f"edited_{name}"
    shutil.copy(source or fetch(name), path)
    with h5py.File(path, "a") as h5:
        edit(h5)
    return path


class TestRegistry:
    """Every PRODML file of the test data reads natively, as dascore's."""

    @pytest.mark.parametrize("name", REGISTRY)
    def test_parity(self, name):
        """Detection, scans, reads and rows equal dascore's, natively."""
        alike(fetch(name))

    def test_large(self):
        """The gzip and shuffle file scans and reads natively."""
        path = fetch(LARGE)
        for call in [lambda dc: dc.scan(path), lambda dc: dc.read(path)]:
            decoded, read = counted(lambda c=call: both(c))
            assert decoded
        assert read

    def test_directory(self, tmp_path):
        """A directory of them, indexed and read by each library."""
        decoded, read = directory(tmp_path, [fetch(x) for x in REGISTRY])
        assert decoded >= len(REGISTRY) and read


class TestWritten:
    """Files dascore's writer makes read natively."""

    @pytest.mark.parametrize("name", sorted(WRITTEN))
    def test_parity(self, tmp_path, name):
        """Each data dtype and dim order reads as dascore's."""
        alike(_written(tmp_path, name))

    def test_compressed(self, tmp_path):
        """Chunked, deflated and shuffled data read natively."""
        encoding = {"data": {"zlib": True, "complevel": 4, "shuffle": True}}
        path = _written(tmp_path, "float32", encoding=encoding)
        with h5py.File(path) as h5:
            assert h5["Acquisition/Raw[0]/RawData"].compression == "gzip"
        alike(path)

    def test_bands_cut_compressed_chunks(self, tmp_path):
        """A fill cut in bands through compressed chunks reads as dascore's."""
        encoding = {"data": {"zlib": True, "chunksizes": (700, 300)}}
        alike(_written(tmp_path, "float64", encoding=encoding))

    def test_chunked(self, tmp_path):
        """Data in chunks of whole rows and of partial rows read natively."""
        for chunks in [(64, 300), (64, 32)]:
            encoding = {"data": {"chunksizes": chunks}}
            alike(_written(tmp_path / str(chunks[1]), "int16", encoding=encoding))


def _two_raw_nodes(h5):
    h5.copy("Acquisition/Raw[0]", "Acquisition/Raw[1]")


def _no_times(h5):
    del h5["Acquisition/Raw[0]/RawDataTime"]


def _nanoseconds(h5):
    node = h5["Acquisition/Raw[0]/RawDataTime"]
    values = node[()] * 1000
    attrs = {k: v for k, v in node.attrs.items() if k != "Uom"}
    del h5["Acquisition/Raw[0]/RawDataTime"]
    new = h5["Acquisition/Raw[0]"].create_dataset("RawDataTime", data=values)
    new.attrs.update(attrs)


def _shapes_disagree(h5):
    h5["Acquisition"].attrs["NumberOfLoci"] = np.int64(400)


def _compound_gauge(h5):
    value = np.array([(1, 2.0)], dtype=[("a", "i4"), ("b", "f8")])
    h5["Acquisition"].attrs["GaugeLength"] = value


def _jittered_times(h5):
    node = h5["Acquisition/Raw[0]/RawDataTime"]
    values = node[()]
    values[len(values) // 2 :] += 5_000_000
    node[...] = values


def _no_rate(h5):
    del h5["Acquisition/Raw[0]"].attrs["OutputDataRate"]


def _bad_pulse_units(h5):
    h5["Acquisition"].attrs["PulseWidth"] = 50.0
    h5["Acquisition"].attrs["PulseWidth.uom"] = "furlong"


def _pulse_units(h5):
    h5["Acquisition"].attrs["PulseWidth"] = np.float32(50.0)
    h5["Acquisition"].attrs["PulseWidthUnit"] = "ns"
    h5["Acquisition"].require_group("Custom").attrs["Laser Wavelength (nm)"] = 1550


def _unknown_units(h5):
    h5["Acquisition/Raw[0]"].attrs["RawDataUnit"] = "UNKNOWN"


def _odd_units(h5):
    h5["Acquisition/Raw[0]"].attrs["RawDataUnit"] = "not a unit at all"


def _odd_data_type(h5):
    h5["Acquisition/Raw[0]"].attrs["RawDescription"] = "Something Else"


def _soft_link(h5):
    h5["Acquisition/Raw[1]"] = h5py.SoftLink("/Acquisition/Raw[0]")


def _version_attr(h5):
    acq = h5["Acquisition"]
    acq.attrs["SchemaVersion"] = acq.attrs["schemaVersion"]
    del acq.attrs["schemaVersion"]


# Edits of a written file: each reads as dascore's, native where the kernel
# reads it.
EDITS = {
    "two_raw_nodes": (_two_raw_nodes, True),
    "no_times": (_no_times, True),
    "nanoseconds": (_nanoseconds, True),
    "shapes_disagree": (_shapes_disagree, False),
    "compound_gauge": (_compound_gauge, False),
    "jittered_times": (_jittered_times, True),
    "no_rate": (_no_rate, True),
    "bad_pulse_units": (_bad_pulse_units, True),
    "pulse_units": (_pulse_units, True),
    "unknown_units": (_unknown_units, True),
    "odd_units": (_odd_units, True),
    "odd_data_type": (_odd_data_type, True),
    "soft_link": (_soft_link, None),
    "version_attr": (_version_attr, True),
}


class TestEdited:
    """Layouts an editor made read as dascore's."""

    @pytest.mark.parametrize("edit", sorted(EDITS))
    def test_edited(self, tmp_path, edit):
        """Detection, scans, reads and rows equal dascore's."""
        how, native = EDITS[edit]
        source = _written(tmp_path, "int16")
        path = _copy(tmp_path, f"{edit}.h5", how, source=source)
        decoded, _ = counted(lambda: both(lambda dc: dc.scan(path)))
        if native is not None:
            assert bool(decoded) is native, edit
        alike(path, native=bool(native))

    def test_keyed(self, tmp_path):
        """Each of two raw nodes reads by its key."""
        path = _copy(tmp_path, "two.h5", _two_raw_nodes, _written(tmp_path, "int16"))
        for key in ["Raw[0]", "Raw[1]", ["Raw[0]", "Raw[1]"], "Raw[9]"]:
            decoded, _ = counted(
                lambda k=key: both(lambda dc: dc.read(path, source_patch_key=k))
            )
            assert decoded

    def test_creation_order(self, tmp_path):
        """An Acquisition listing its members in creation order is declined."""
        path = tmp_path / "ordered.h5"
        with h5py.File(_written(tmp_path, "int16")) as src:
            with h5py.File(path, "w") as dst:
                acq = dst.create_group("Acquisition", track_order=True)
                for name in src["Acquisition"]:
                    src.copy(f"Acquisition/{name}", acq)
                for k, v in src["Acquisition"].attrs.items():
                    acq.attrs[k] = v
                for k, v in src.attrs.items():
                    dst.attrs[k] = v
        decoded, _ = counted(lambda: both(lambda dc: dc.scan(path)))
        assert not decoded
        alike(path, native=False)

    def test_fbe_unit_on_processed(self, tmp_path):
        """A band unit stated on Processed reads as dascore's."""

        def edit(h5):
            fbe = h5["Acquisition/Processed/Fbe[0]"]
            unit = fbe.attrs["FbeDataUnit"]
            del fbe.attrs["FbeDataUnit"]
            h5["Acquisition/Processed"].attrs["FbeDataUnit"] = unit

        alike(_copy(tmp_path, "prodml_fbe_1.h5", edit))

    def test_fbe_loci_on_processed(self, tmp_path):
        """Band loci stated on Processed, as Sintela ONYX writes them."""

        def edit(h5):
            fbe = h5["Acquisition/Processed/Fbe[0]"]
            processed = h5["Acquisition/Processed"]
            for name in ("NumberOfLoci", "StartLocusIndex"):
                processed.attrs[name] = fbe.attrs[name]
                del fbe.attrs[name]

        alike(_copy(tmp_path, "prodml_fbe_1.h5", edit))


class TestFill:
    """Windows of the stored data read as dascore's, natively."""

    def test_windows(self):
        """Windows at the edges, inside, empty and across chunks of rows."""
        path = fetch("prodml_2.1.h5")  # chunks of 1024 rows
        cases = [
            {"time": (0, 5)},
            {"time": (1000, 1100), "distance": (3, 9)},
            {"time": (2047, 2049)},
            {"time": (11_990, 12_000), "distance": (500, 512)},
            {"time": (100, 100)},
            {"distance": (511, 512)},
        ]
        for select in cases:
            _, read = counted(
                lambda s=select: both(lambda dc: dc.read(path, samples=True, **s))
            )
            assert read or select == {"time": (100, 100)}

    def test_selected_rows(self):
        """A spool's rows selected before reading fill only their window."""
        path = fetch("prodml_2.0.h5")
        both(lambda dc: dc.spool(path).select(time=(10, 20), samples=True)[0])
        for call in reads(path)[:2]:
            both(call)
